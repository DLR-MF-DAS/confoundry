"""Export the exact per-pixel/window data matrix used by DirectLiNGAM.

The command applies the same configured temporal shifts and complete-case
filtering as ``per_pixel_graph_discovery.py``, randomly selects one center
pixel whose complete square neighborhood is available, and writes the pooled
pixel/window observations to one CSV file.

Run repeatedly with different ``--seed`` values to export different points.
"""

from __future__ import annotations

from confoundry._progress import report


import json
from pathlib import Path
from typing import Any, Mapping, Sequence


import duckdb
import numpy as np
import pandas as pd
import yaml

from confoundry.causal.discovery import (
    get_pixel_window_group,
    parse_columns,
    quote_identifier,
)

PixelKey = tuple[int, int]


def expected_window_keys(pixel_key: PixelKey, window_size: int) -> list[PixelKey]:
    """Return all pixel keys in the square neighborhood around ``pixel_key``."""
    row, col = pixel_key
    return [
        (r, c)
        for r in range(row - window_size, row + window_size + 1)
        for c in range(col - window_size, col + window_size + 1)
    ]


def has_complete_window(
    pixel_key: PixelKey,
    group_lookup: Mapping[PixelKey, pd.DataFrame],
    window_size: int,
    labels: Sequence[str],
    min_samples: int,
    require_equal_time_index: bool,
    order_cols: Sequence[str],
) -> bool:
    """Check whether every pixel and required value in a window is available."""
    keys = expected_window_keys(pixel_key, window_size)

    if any(key not in group_lookup for key in keys):
        return False

    groups = [group_lookup[key] for key in keys]
    if any(group[list(labels)].isna().any().any() for group in groups):
        return False

    if require_equal_time_index:
        reference = set(
            map(tuple, groups[0][list(order_cols)].drop_duplicates().to_numpy())
        )
        for group in groups[1:]:
            current = set(
                map(tuple, group[list(order_cols)].drop_duplicates().to_numpy())
            )
            if current != reference:
                return False

    pooled_samples = sum(len(group) for group in groups)
    return pooled_samples >= min_samples


def select_random_pixel(
    candidates: Sequence[PixelKey],
    seed: int | None,
) -> PixelKey:
    """Select one candidate pixel reproducibly when a seed is supplied."""
    if not candidates:
        raise ValueError(
            "No center pixel has a complete window satisfying the requested availability and sample constraints."
        )

    rng = np.random.default_rng(seed)
    return candidates[int(rng.integers(0, len(candidates)))]


def export_window(
    config_path: str | Path,
    *,
    window_size: int = 0,
    min_samples: int = 50,
    seed: int | None = None,
    output_path: str | Path | None = None,
    require_equal_time_index: bool = True,
    include_metadata: bool = True,
) -> Path:
    """Write one random complete DirectLiNGAM pixel/window matrix to CSV.

    Parameters
    ----------
    config_path
        Experiment YAML configuration used by graph discovery.
    window_size
        Neighborhood radius, matching graph discovery. A value of 1 gives a 3x3 window; 2 gives a 5x5 window.
    min_samples
        Minimum pooled sample count, matching graph discovery.
    seed
        Random seed. Change it to select another reproducible point.
    output_path
        Output CSV path. By default, a filename containing the selected row, column, window size, and seed is written beside the config.
    require_equal_time_index
        Require every pixel in the window to contain the same year/month observations after shifting and complete-case filtering.
    include_metadata
        Include row, col, year, and month alongside the model variables.

    Returns
    -------
    Path
        Return the output directory or report path; write the configured scientific artifacts.
    """
    config_path = Path(config_path) if config_path is not None else None
    if window_size is not None and (window_size < 0):
        raise ValueError("Invalid window_size: outside the supported range or choices")
    if min_samples is not None and (min_samples < 1):
        raise ValueError("Invalid min_samples: outside the supported range or choices")
    output_path = Path(output_path) if output_path is not None else None
    row_col_cols = ["row", "col"]
    order_cols = ["year", "month"]

    with config_path.open("r", encoding="utf-8") as fd:
        config_data: dict[str, Any] = yaml.safe_load(fd)

    experiment_dir = config_path.parent
    experiment_name = str(config_data["name"])
    input_db = experiment_dir / f"{experiment_name}_ard.duckdb"
    input_table = experiment_name
    column_specs = config_data["columns"]

    if not input_db.exists():
        raise ValueError(f"Input database does not exist: {input_db}")

    con = duckdb.connect(input_db, read_only=True)
    try:
        tables = set(con.sql("SHOW TABLES").df()["name"])
        if input_table not in tables:
            raise ValueError(
                f"{input_table!r} not found in {input_db}. Available tables: {sorted(tables)}"
            )
        df = con.execute(f"SELECT * FROM {quote_identifier(input_table)}").fetchdf()
    finally:
        con.close()

    required = row_col_cols + order_cols
    missing_required = [column for column in required if column not in df.columns]
    if missing_required:
        raise ValueError(f"Input table is missing required columns: {missing_required}")

    shifted_df, labels, label_lags = parse_columns(
        df=df,
        group_cols=row_col_cols,
        order_cols=order_cols,
        column_specs=column_specs,
    )
    shifted_df = shifted_df.dropna(subset=list(labels) + row_col_cols + order_cols)

    groups = list(shifted_df.groupby(row_col_cols, sort=True))
    group_lookup: dict[PixelKey, pd.DataFrame] = {
        (int(pixel_key[0]), int(pixel_key[1])): group.copy()
        for pixel_key, group in groups
    }

    candidates = [
        pixel_key
        for pixel_key in group_lookup
        if has_complete_window(
            pixel_key=pixel_key,
            group_lookup=group_lookup,
            window_size=window_size,
            labels=labels,
            min_samples=min_samples,
            require_equal_time_index=require_equal_time_index,
            order_cols=order_cols,
        )
    ]

    selected_key = select_random_pixel(candidates, seed=seed)

    window_group = get_pixel_window_group(
        pixel_key=selected_key,
        group_lookup=group_lookup,
        window_size=window_size,
    )
    if window_group is None:
        raise ValueError(f"Unexpectedly failed to construct window for {selected_key}.")

    complete_group = window_group.dropna(subset=list(labels)).copy()
    complete_group = complete_group.sort_values(row_col_cols + order_cols).reset_index(
        drop=True
    )

    if len(complete_group) < min_samples:
        raise ValueError(
            f"Selected window has only {len(complete_group)} samples; {min_samples} are required."
        )

    export_columns = (
        row_col_cols + order_cols + list(labels) if include_metadata else list(labels)
    )
    export_df = complete_group[export_columns].copy()
    export_df.insert(0, "row_id", np.arange(1, len(export_df) + 1, dtype=np.int64))

    row, col = selected_key
    seed_token = "random" if seed is None else str(seed)
    if output_path is None:
        output_path = experiment_dir / (
            f"{experiment_name}_directlingam_input_"
            f"row{row}_col{col}_window{window_size}_seed{seed_token}.csv"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False)

    metadata_path = output_path.with_suffix(".metadata.json")
    metadata = {
        "experiment": experiment_name,
        "config_path": str(config_path),
        "input_db": str(input_db),
        "input_table": input_table,
        "selected_center_row": row,
        "selected_center_col": col,
        "window_size": window_size,
        "window_shape": [2 * window_size + 1, 2 * window_size + 1],
        "window_pixel_count": (2 * window_size + 1) ** 2,
        "n_exported_rows": int(len(export_df)),
        "row_id_column": "row_id",
        "row_id_definition": "Sequential 1-based identifier after final sorting and filtering",
        "model_variables": list(labels),
        "configured_shifts": {str(name): int(lag) for name, lag in label_lags.items()},
        "min_samples": min_samples,
        "seed": seed,
        "require_equal_time_index": require_equal_time_index,
        "includes_metadata_columns": include_metadata,
        "csv_path": str(output_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report(f"Selected center pixel: row={row}, col={col}")
    report(f"Window: {(2 * window_size + 1)}x{(2 * window_size + 1)} pixels")
    report(f"Exported observations: {len(export_df)}")
    report(f"CSV: {output_path}")
    report(f"Metadata: {metadata_path}")
    return output_path
