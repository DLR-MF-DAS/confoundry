"""Classify held-out-year NDVI anomaly classes from historical graph features.

This command is a graph-feature classification baseline, not a causal holdout
validation of the fitted structural models.  For causal validation on an
unseen year, use ``confoundry.causal_holdout_validation`` after using this
command with ``--prepare-data-only`` if evaluation-year ARD rows need to be
downloaded/regathered.

The classifier baseline tests whether graphs learned from a historical period
contain information about a later vegetation state that was not used during
graph discovery. It expects the standard Confoundry outputs next to the
experiment configuration:

* ``<name>_ard.duckdb`` with the long-form pixel time series.
* ``<name>_graphs.duckdb`` with existing historical graph-discovery output.

The target is computed from the ARD table by comparing evaluation-year NDVI
against a pixel-wise historical monthly climatology. The classifier receives
graph features only from the already discovered graphs, so the evaluation year
must be absent from graph discovery for the experiment to be temporally held
out. This command never rebuilds the graph database. If validation-year ARD rows
are missing, it can regather ARD from the source catalog with
``--regather-if-missing``. If the source catalog is also missing supported
target rasters or shifted ERA5 model covariates, ``--download-if-missing`` can
first download them into the source catalog.
"""

from __future__ import annotations

from confoundry._progress import report


import datetime
import json
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence


import duckdb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from confoundry._io import ensure_identifier, require_files, write_dataframe_table
from confoundry.validation.landcover import (
    add_spatial_blocks,
    build_graph_features,
    choose_number_of_folds,
    evaluate_model,
    fit_final_model_and_importance,
    make_classifier,
    plot_confusion,
    plot_feature_importance,
    plot_metrics,
)
from confoundry.data.landcover import load_graph_rows


def read_config(config_path: Path) -> dict[str, Any]:
    """Read and minimally validate a Confoundry experiment config."""
    with config_path.open("r", encoding="utf-8") as fd:
        config = yaml.safe_load(fd) or {}
    if not isinstance(config, dict):
        raise ValueError("Experiment YAML must contain a mapping.")
    required = ["name", "columns"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Configuration is missing required keys: {missing}")
    return config


def configured_column_names(config: Mapping[str, Any]) -> list[str]:
    """Return configured variable names from the experiment config."""
    columns = config.get("columns")
    if not isinstance(columns, list):
        raise ValueError("config['columns'] must be a list.")
    return [str(spec["name"]) for spec in columns]


def table_columns(db_path: Path, table: str) -> set[str]:
    """Return DuckDB table columns."""
    con = duckdb.connect(db_path, read_only=True)
    try:
        tables = set(con.sql("SHOW TABLES").df()["name"])
        if table not in tables:
            raise ValueError(
                f"{table!r} not found in {db_path}. Available tables: {sorted(tables)}"
            )
        return set(
            con.execute(f"DESCRIBE {ensure_identifier(table)}").fetchdf()["column_name"]
        )
    finally:
        con.close()


def year_is_available(
    ard_db: Path,
    table: str,
    target_variable: str,
    evaluation_year: int,
) -> bool:
    """Return whether ARD rows exist for the target variable in a year."""
    con = duckdb.connect(ard_db, read_only=True)
    try:
        rows = con.execute(
            f"""
            SELECT COUNT(*) AS n
            FROM {ensure_identifier(table)}
            WHERE year = ?
              AND {ensure_identifier(target_variable)} IS NOT NULL
            """,
            [evaluation_year],
        ).fetchone()[0]
        return int(rows) > 0
    finally:
        con.close()


def source_catalog_months(
    source_db: Path,
    source_names: set[str],
    evaluation_year: int,
) -> set[int]:
    """Return source-catalog months available for target-year source rasters."""
    if not source_db.exists():
        return set()
    con = duckdb.connect(source_db, read_only=True)
    try:
        tables = set(con.sql("SHOW TABLES").df()["name"])
        if "geotiff_catalog" not in tables:
            return set()
        rows = con.execute(
            """
            SELECT DISTINCT month
            FROM geotiff_catalog
            WHERE year = ?
              AND variable_name IN (
            """
            + ", ".join(["?"] * len(source_names))
            + ")",
            [evaluation_year, *sorted(source_names)],
        ).fetchall()
        return {int(row[0]) for row in rows if row[0] is not None}
    finally:
        con.close()


def target_source_names(
    config: Mapping[str, Any],
    target_variable: str,
) -> set[str]:
    """Return source catalog variable names that map to a normalized target."""
    name_map = config.get("name_map") or {}
    source_names = {
        str(source_name)
        for source_name, normalized_name in dict(name_map).items()
        if str(normalized_name) == target_variable
    }
    source_names.add(target_variable)
    return source_names


def shift_year_month(year: int, month: int, delta_months: int) -> tuple[int, int]:
    """Shift a year/month pair by a number of months."""
    absolute = year * 12 + (month - 1) + delta_months
    return absolute // 12, absolute % 12 + 1


def configured_shift(config: Mapping[str, Any], variable: str) -> int:
    """Return configured temporal shift for a variable."""
    for spec in config["columns"]:
        if str(spec["name"]) == variable:
            return int(spec.get("shift", 0))
    return 0


def model_year_months_for_target(
    config: Mapping[str, Any],
    target_variable: str,
    evaluation_year: int,
    target_months: Sequence[int],
) -> set[tuple[int, int]]:
    """Return model-row months needed to predict observed target months."""
    shift = configured_shift(config, target_variable)
    return {
        shift_year_month(evaluation_year, int(month), shift) for month in target_months
    }


def configured_era5_variables(config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return ERA5 variable specs from supported config layouts."""
    downloaders = config.get("downloaders") or {}
    candidates = [
        ((downloaders.get("classes") or {}).get("era5") or {}).get("variables"),
        (downloaders.get("era5") or {}).get("variables"),
    ]
    for variables in candidates:
        if isinstance(variables, list):
            result = []
            for variable in variables:
                if not isinstance(variable, Mapping):
                    continue
                if "full_name" not in variable or "short_name" not in variable:
                    continue
                result.append(
                    {
                        "full_name": str(variable["full_name"]),
                        "short_name": str(variable["short_name"]),
                    }
                )
            return result
    return []


def source_catalog_year_months(
    source_db: Path,
    source_name: str,
) -> set[tuple[int, int]]:
    """Return available year/month pairs for a source catalog variable."""
    if not source_db.exists():
        return set()
    con = duckdb.connect(source_db, read_only=True)
    try:
        tables = set(con.sql("SHOW TABLES").df()["name"])
        if "geotiff_catalog" not in tables:
            return set()
        rows = con.execute(
            """
            SELECT DISTINCT year, month
            FROM geotiff_catalog
            WHERE variable_name = ?
            """,
            [source_name],
        ).fetchall()
        return {
            (int(year), int(month))
            for year, month in rows
            if year is not None and month is not None
        }
    finally:
        con.close()


def load_experiment_geometry(
    config_path: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Load the experiment GeoJSON geometry used by downloaders."""
    geojson_value = config.get("geojson") or config.get("geojson_path")
    if geojson_value is None:
        raise ValueError(
            "Configuration does not define 'geojson' or 'geojson_path'; cannot download missing target rasters."
        )
    geojson_path = Path(str(geojson_value))
    if not geojson_path.is_absolute():
        geojson_path = config_path.parent / geojson_path
    with geojson_path.open("r", encoding="utf-8") as fd:
        geojson = json.load(fd)
    try:
        return geojson["features"][0]["geometry"]
    except Exception as exc:
        raise ValueError(
            f"Could not read a GeoJSON geometry from {geojson_path}."
        ) from exc


def ensure_geotiff_catalog(con: duckdb.DuckDBPyConnection) -> None:
    """Create the minimal source catalog table required by gather.py."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS geotiff_catalog (
            variable_name VARCHAR,
            frequency VARCHAR,
            root_dir VARCHAR,
            file_name VARCHAR,
            year INTEGER,
            month INTEGER,
            data_source VARCHAR,
            download_successful BOOLEAN,
            error VARCHAR
        )
        """
    )


def insert_download_reports(
    source_db: Path,
    source_variable: str | None,
    frequency: str,
    reports: Sequence[Any],
) -> int:
    """Insert successful download reports into the source catalog."""
    successful = [
        report
        for report in reports
        if bool(report.download_successful) and Path(report.path).exists()
    ]
    if not successful:
        return 0

    con = duckdb.connect(source_db)
    try:
        ensure_geotiff_catalog(con)
        catalog_schema = con.execute("DESCRIBE geotiff_catalog").fetchdf()
        catalog_columns = set(catalog_schema["column_name"])
        for report in successful:
            path = Path(report.path).resolve()
            year = int(report.acquisition_time.year)
            month = int(report.acquisition_time.month)
            variable_name = (
                source_variable
                if source_variable is not None
                else str(report.variable_name)
            )
            acquisition_time = report.acquisition_time
            catalog_id: Any
            catalog_id_type = ""
            if "catalog_id" in catalog_columns:
                catalog_id_type = str(
                    catalog_schema.loc[
                        catalog_schema["column_name"] == "catalog_id",
                        "column_type",
                    ].iloc[0]
                ).upper()
                if any(token in catalog_id_type for token in ["INT", "HUGEINT"]):
                    max_id = con.execute(
                        "SELECT COALESCE(MAX(catalog_id), 0) FROM geotiff_catalog"
                    ).fetchone()[0]
                    catalog_id = int(max_id) + 1
                else:
                    catalog_id = str(uuid.uuid4())
            else:
                catalog_id = None
            con.execute(
                """
                DELETE FROM geotiff_catalog
                WHERE variable_name = ? AND year = ? AND month = ?
                """,
                [variable_name, year, month],
            )
            row_values: dict[str, Any] = {
                "variable_name": variable_name,
                "frequency": frequency,
                "root_dir": str(path.parent),
                "file_name": path.name,
                "year": year,
                "month": month,
                "catalog_id": catalog_id,
                "data_source": str(report.data_source),
                "source": str(report.data_source),
                "download_successful": bool(report.download_successful),
                "download_status": (
                    "success" if report.download_successful else "failed"
                ),
                "status": "success" if report.download_successful else "failed",
                "error": report.error,
                "path": str(path),
                "acquisition_time": acquisition_time,
                "acquisition_date": acquisition_time.date(),
                "date": acquisition_time.date(),
                "created_at": datetime.datetime.now(datetime.timezone.utc),
                "updated_at": datetime.datetime.now(datetime.timezone.utc),
            }
            insert_columns = [
                column
                for column in row_values
                if column in catalog_columns and row_values[column] is not None
            ]
            if not {
                "variable_name",
                "frequency",
                "root_dir",
                "file_name",
                "year",
                "month",
            }.issubset(insert_columns):
                raise ValueError(
                    "geotiff_catalog is missing one or more columns required by gather.py: variable_name, frequency, root_dir, file_name, year, month."
                )
            missing_required = []
            for _idx, schema_row in catalog_schema.iterrows():
                column_name = str(schema_row["column_name"])
                nullable = str(schema_row["null"]).upper()
                default = schema_row["default"]
                if (
                    nullable == "NO"
                    and column_name not in insert_columns
                    and pd.isna(default)
                ):
                    missing_required.append(column_name)
            if missing_required:
                raise ValueError(
                    "geotiff_catalog has required column(s) that this command does not know how to populate: "
                    + ", ".join(sorted(missing_required))
                )
            placeholders = ", ".join(["?"] * len(insert_columns))
            column_sql = ", ".join(
                ensure_identifier(column) for column in insert_columns
            )
            con.execute(
                f"""
                INSERT INTO geotiff_catalog ({column_sql})
                VALUES ({placeholders})
                """,
                [row_values[column] for column in insert_columns],
            )
    finally:
        con.close()
    return len(successful)


def download_missing_target_sources(
    config_path: Path,
    config: Mapping[str, Any],
    source_db: Path,
    target_variable: str,
    evaluation_year: int,
    target_months: Sequence[int],
) -> None:
    """Download missing source rasters for the held-out target variable."""
    source_names = target_source_names(config, target_variable)
    if "modis_ndvi" not in source_names:
        raise ValueError(
            "Automatic source download is currently implemented for targets mapped from 'modis_ndvi'. Download the target rasters manually or add a downloader mapping for this target."
        )

    polygon = load_experiment_geometry(config_path, config)
    month_values = sorted({int(month) for month in target_months})
    start = datetime.datetime(evaluation_year, min(month_values), 1)
    end = datetime.datetime(evaluation_year, max(month_values), 1)
    output_dir = config_path.parent / "data" / "modis_ndvi"
    cache_dir = config_path.parent / "cache" / "modis_ndvi"

    report(
        "Downloading missing MODIS NDVI source rasters for "
        f"{evaluation_year}, months {', '.join(map(str, month_values))}..."
    )
    from confoundry.downloaders.modis_ndvi import MODISNDVIDownloader

    downloader = MODISNDVIDownloader(cache_dir=cache_dir)
    reports = downloader.download(
        polygon=polygon,
        time_frame=(start, end),
        output_dir=output_dir,
        show_progress=True,
    )
    inserted = insert_download_reports(
        source_db=source_db,
        source_variable="modis_ndvi",
        frequency=downloader.frequency,
        reports=[
            report
            for report in reports
            if int(report.acquisition_time.month) in month_values
        ],
    )
    if inserted == 0:
        errors = [
            f"{report.acquisition_time:%Y-%m}: {report.error}"
            for report in reports
            if not report.download_successful
        ]
        details = "\n".join(errors[:10])
        raise ValueError(
            "No MODIS NDVI rasters were downloaded successfully."
            + (f"\n{details}" if details else "")
        )
    report(f"Added {inserted} MODIS NDVI raster(s) to {source_db}.")


def download_missing_era5_sources(
    config_path: Path,
    config: Mapping[str, Any],
    source_db: Path,
    required_year_months: set[tuple[int, int]],
) -> None:
    """Download missing configured ERA5 source rasters for model months."""
    variables = configured_era5_variables(config)
    if not variables or not required_year_months:
        return

    missing_by_variable: dict[str, set[tuple[int, int]]] = {}
    for variable in variables:
        source_name = variable["full_name"]
        available = source_catalog_year_months(source_db, source_name)
        missing = required_year_months - available
        if missing:
            missing_by_variable[source_name] = missing

    if not missing_by_variable:
        return

    all_missing_months = sorted(set().union(*missing_by_variable.values()))
    polygon = load_experiment_geometry(config_path, config)
    output_dir = config_path.parent / "data" / "era5"
    cache_dir = config_path.parent / "cache" / "era5"

    report(
        "Downloading missing ERA5 source rasters for model month(s): "
        + ", ".join(f"{year}-{month:02d}" for year, month in all_missing_months)
    )
    from confoundry.downloaders.era5 import ERA5Downloader

    inserted_total = 0
    for year, month in all_missing_months:
        month_variables = [
            variable
            for variable in variables
            if (year, month)
            in missing_by_variable.get(
                variable["full_name"],
                set(),
            )
        ]
        if not month_variables:
            continue
        downloader = ERA5Downloader(
            variables=month_variables,
            cache_dir=cache_dir,
        )
        when = datetime.datetime(year, month, 1)
        reports = downloader.download(
            polygon=polygon,
            time_frame=(when, when),
            output_dir=output_dir,
            show_progress=True,
        )
        inserted_total += insert_download_reports(
            source_db=source_db,
            source_variable=None,
            frequency=downloader.frequency,
            reports=reports,
        )

    if inserted_total == 0:
        raise ValueError("No missing ERA5 rasters were downloaded successfully.")
    report(f"Added {inserted_total} ERA5 raster(s) to {source_db}.")


def ensure_validation_sources(
    config_path: Path,
    config: Mapping[str, Any],
    source_db: Path,
    target_variable: str,
    evaluation_year: int,
    target_months: Sequence[int],
    download_if_missing: bool,
) -> None:
    """Ensure source catalog has target rasters and shifted model covariates."""
    source_names = target_source_names(config, target_variable)
    requested_months = {int(month) for month in target_months}
    available_months = source_catalog_months(
        source_db,
        source_names,
        evaluation_year,
    )
    missing_target_months = requested_months - available_months
    if missing_target_months:
        if not download_if_missing:
            raise ValueError(
                f"The source catalog does not contain {target_variable!r} rasters for {evaluation_year} month(s) {sorted(missing_target_months)}. Pass --download-if-missing to download supported target rasters, or extend the source catalog manually."
            )
        download_missing_target_sources(
            config_path=config_path,
            config=config,
            source_db=source_db,
            target_variable=target_variable,
            evaluation_year=evaluation_year,
            target_months=target_months,
        )

    required_model_months = model_year_months_for_target(
        config=config,
        target_variable=target_variable,
        evaluation_year=evaluation_year,
        target_months=target_months,
    )
    if download_if_missing:
        download_missing_era5_sources(
            config_path=config_path,
            config=config,
            source_db=source_db,
            required_year_months=required_model_months,
        )

    available_months = source_catalog_months(
        source_db,
        source_names,
        evaluation_year,
    )
    missing_target_months = requested_months - available_months
    if missing_target_months and not available_months.intersection(requested_months):
        raise ValueError(
            f"No requested {target_variable!r} source rasters are available for {evaluation_year} after download."
        )
    if missing_target_months:
        report(
            "Warning: source rasters are still missing for requested target "
            f"month(s) {sorted(missing_target_months)}. Continuing with "
            f"available month(s) {sorted(requested_months & available_months)}."
        )


def ensure_evaluation_year(
    config_path: Path,
    config: Mapping[str, Any],
    ard_db: Path,
    source_db: Path,
    table: str,
    target_variable: str,
    evaluation_year: int,
    target_months: Sequence[int],
    regather_if_missing: bool,
    download_if_missing: bool,
) -> None:
    """Ensure evaluation-year ARD rows exist, optionally rebuilding ARD."""
    target_available = year_is_available(
        ard_db,
        table,
        target_variable,
        evaluation_year,
    )
    if target_available and not (regather_if_missing and download_if_missing):
        return

    if not regather_if_missing:
        raise ValueError(
            f"No non-null {target_variable!r} ARD rows found for {evaluation_year}. Download/source the evaluation year and rerun gather.py, or pass --regather-if-missing if the source DB already contains the rasters."
        )

    ensure_validation_sources(
        config_path=config_path,
        config=config,
        source_db=source_db,
        target_variable=target_variable,
        evaluation_year=evaluation_year,
        target_months=target_months,
        download_if_missing=download_if_missing,
    )

    report("Rebuilding/extending ARD from the source catalog with confoundry.gather...")
    from confoundry.data.ingestion import gather_from_config

    gather_from_config(config_path)
    if not year_is_available(ard_db, table, target_variable, evaluation_year):
        raise ValueError(
            f"ARD rebuild completed, but {target_variable!r} rows for {evaluation_year} are still missing."
        )


def load_ndvi_anomaly_targets(
    ard_db: Path,
    table: str,
    target_variable: str,
    evaluation_year: int,
    baseline_start_year: int | None,
    baseline_end_year: int | None,
    months: Sequence[int],
) -> pd.DataFrame:
    """Compute held-out-year NDVI anomaly and z-score per graph pixel."""
    month_values = [int(month) for month in months]
    if not month_values:
        raise ValueError("At least one target month is required.")
    if any(month < 1 or month > 12 for month in month_values):
        raise ValueError("Target months must lie in 1..12.")

    where_baseline = ["year <> ?"]
    params: list[Any] = [evaluation_year]
    if baseline_start_year is not None:
        where_baseline.append("year >= ?")
        params.append(int(baseline_start_year))
    if baseline_end_year is not None:
        where_baseline.append("year <= ?")
        params.append(int(baseline_end_year))

    month_sql = ", ".join(["?"] * len(month_values))
    target_sql = ensure_identifier(target_variable)
    table_sql = ensure_identifier(table)

    con = duckdb.connect(ard_db, read_only=True)
    try:
        query = f"""
        WITH baseline_monthly AS (
            SELECT
                row,
                col,
                month,
                AVG({target_sql}) AS climatology_mean,
                STDDEV_POP({target_sql}) AS climatology_sd,
                COUNT({target_sql}) AS climatology_n
            FROM {table_sql}
            WHERE {" AND ".join(where_baseline)}
              AND month IN ({month_sql})
              AND {target_sql} IS NOT NULL
            GROUP BY row, col, month
        ),
        evaluation_monthly AS (
            SELECT
                row,
                col,
                month,
                AVG(x) AS longitude,
                AVG(y) AS latitude,
                AVG({target_sql}) AS evaluation_value
            FROM {table_sql}
            WHERE year = ?
              AND month IN ({month_sql})
              AND {target_sql} IS NOT NULL
            GROUP BY row, col, month
        ),
        joined AS (
            SELECT
                e.row,
                e.col,
                e.month,
                e.longitude,
                e.latitude,
                e.evaluation_value,
                b.climatology_mean,
                b.climatology_sd,
                b.climatology_n,
                e.evaluation_value - b.climatology_mean AS anomaly,
                CASE
                    WHEN b.climatology_sd > 0
                    THEN (e.evaluation_value - b.climatology_mean)
                         / b.climatology_sd
                    ELSE NULL
                END AS anomaly_z
            FROM evaluation_monthly AS e
            JOIN baseline_monthly AS b
              ON e.row = b.row
             AND e.col = b.col
             AND e.month = b.month
        )
        SELECT
            row,
            col,
            AVG(longitude) AS longitude,
            AVG(latitude) AS latitude,
            AVG(evaluation_value) AS evaluation_value,
            AVG(climatology_mean) AS climatology_mean,
            AVG(climatology_sd) AS climatology_sd,
            AVG(climatology_n) AS climatology_n,
            AVG(anomaly) AS ndvi_anomaly,
            AVG(anomaly_z) AS ndvi_anomaly_z,
            COUNT(*) AS n_target_months
        FROM joined
        GROUP BY row, col
        ORDER BY row, col
        """
        all_params = [
            *params,
            *month_values,
            evaluation_year,
            *month_values,
        ]
        targets = con.execute(query, all_params).fetchdf()
    finally:
        con.close()

    if targets.empty:
        raise ValueError(
            "No held-out NDVI anomaly targets could be computed. Check the evaluation year, target months, and baseline period."
        )
    return targets


def assign_target_classes(
    targets: pd.DataFrame,
    class_mode: str,
    n_quantile_classes: int,
    z_threshold: float,
) -> pd.DataFrame:
    """Add a categorical prediction target to anomaly rows."""
    result = targets.copy()
    if class_mode == "quantile":
        if n_quantile_classes < 2:
            raise ValueError("--n-quantile-classes must be >= 2.")
        codes = pd.qcut(
            result["ndvi_anomaly"],
            q=n_quantile_classes,
            labels=False,
            duplicates="drop",
        )
        n_classes = int(codes.max()) + 1 if not codes.dropna().empty else 0
        labels = [
            f"q{idx + 1}_lowest"
            if idx == 0
            else f"q{idx + 1}_highest"
            if idx == n_classes - 1
            else f"q{idx + 1}"
            for idx in range(n_classes)
        ]
        result["target_class"] = codes.map(
            {idx: label for idx, label in enumerate(labels)}
        )
    elif class_mode == "zscore":
        result["target_class"] = np.select(
            [
                result["ndvi_anomaly_z"] <= -float(z_threshold),
                result["ndvi_anomaly_z"] >= float(z_threshold),
            ],
            [
                "negative_anomaly",
                "positive_anomaly",
            ],
            default="near_normal",
        )
    else:
        raise ValueError(f"Unknown class mode: {class_mode}")

    result = result.dropna(subset=["target_class"]).copy()
    result["target_class"] = result["target_class"].astype(str)
    if result["target_class"].nunique() < 2:
        raise ValueError(
            "Fewer than two target classes were produced. Try quantile mode, more target months, or a less strict z-score threshold."
        )
    return result


def compute_historical_raw_features(
    ard_db: Path,
    table: str,
    graph_pixels: pd.DataFrame,
    variables: Sequence[str],
    graph_window_size: int,
    evaluation_year: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute raw summary features using only years before evaluation."""
    if not variables:
        return graph_pixels[["row", "col"]].copy(), []

    con = duckdb.connect(ard_db, read_only=True)
    try:
        available_columns = table_columns(ard_db, table)
        usable_variables = [
            variable for variable in variables if variable in available_columns
        ]
        if not usable_variables:
            return graph_pixels[["row", "col"]].copy(), []

        con.register(
            "_graph_pixels",
            graph_pixels[["row", "col"]].drop_duplicates(),
        )
        aggregates: list[str] = []
        raw_columns: list[str] = []
        for variable in usable_variables:
            variable_sql = ensure_identifier(variable)
            mean_name = f"raw_historical_mean_{variable}"
            std_name = f"raw_historical_std_{variable}"
            aggregates.extend(
                [
                    f"AVG(a.{variable_sql}) AS {ensure_identifier(mean_name)}",
                    f"STDDEV_POP(a.{variable_sql}) AS {ensure_identifier(std_name)}",
                ]
            )
            raw_columns.extend([mean_name, std_name])

        query = f"""
            SELECT
                gp.row,
                gp.col,
                {", ".join(aggregates)}
            FROM _graph_pixels AS gp
            JOIN {ensure_identifier(table)} AS a
              ON a.row BETWEEN gp.row - {int(graph_window_size)}
                           AND gp.row + {int(graph_window_size)}
             AND a.col BETWEEN gp.col - {int(graph_window_size)}
                           AND gp.col + {int(graph_window_size)}
             AND a.year < {int(evaluation_year)}
            GROUP BY gp.row, gp.col
            ORDER BY gp.row, gp.col
        """
        raw_df = con.execute(query).fetchdf()
    finally:
        try:
            con.unregister("_graph_pixels")
        except Exception:
            pass
        con.close()
    return raw_df, raw_columns


def plot_anomaly_map(samples: pd.DataFrame, output_path: Path) -> None:
    """Plot held-out-year NDVI anomaly by pixel coordinate."""
    figure, axis = plt.subplots(figsize=(8.0, 7.0))
    scatter = axis.scatter(
        samples["col"],
        samples["row"],
        c=samples["ndvi_anomaly"],
        s=4,
        cmap="RdYlGn",
        alpha=0.8,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Column")
    axis.set_ylabel("Row")
    axis.set_title("Held-out-year NDVI anomaly")
    figure.colorbar(scatter, ax=axis, label="NDVI anomaly")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def predict_future_ndvi(
    config_path: str | Path,
    *,
    evaluation_year: int,
    target_variable: str | None = None,
    target_months: tuple[int, ...] = (6, 7, 8, 9),
    baseline_start_year: int | None = None,
    baseline_end_year: int | None = None,
    graph_table: str = "pixel_graphs",
    graph_window_size: int = 0,
    feature_set: str = "combined",
    excluded_variables: tuple[str, ...] = ("month_sin", "month_cos"),
    class_mode: str = "quantile",
    n_quantile_classes: int = 3,
    z_threshold: float = 1.0,
    min_class_samples: int = 20,
    block_size_km: float = 100.0,
    folds: int = 5,
    classifier_name: str = "random_forest",
    trees: int = 500,
    workers: int = -1,
    seed: int = 0,
    raw_baseline: bool = True,
    regather_if_missing: bool = False,
    download_if_missing: bool = False,
    prepare_data_only: bool = False,
    output_dir: str | Path | None = None,
    top_features: int = 30,
) -> Path:
    """Classify held-out-year NDVI anomaly classes from historical graphs.

    Parameters
    ----------
    config_path
        Experiment YAML configuration.
    evaluation_year
        Held-out year used only for target construction.
    target_variable
        Vegetation variable to predict. Defaults to reference_var or ndvi.
    target_months
        Month included in the held-out target. Repeat as needed.
    graph_table
        Table containing graph-discovery output.
    graph_window_size
        Neighborhood radius used during graph discovery.
    excluded_variables
        Graph/raw variable to omit from features. Repeat as needed.
    class_mode
        How to convert continuous anomaly values into classes.
    z_threshold
        Absolute z-score threshold for zscore class mode.
    raw_baseline
        Evaluate historical raw-summary and combined baselines.
    regather_if_missing
        Rebuild/extend the ARD table from the source DB if the evaluation year is absent. This never changes the graph DB.
    download_if_missing
        Download supported target rasters and shifted ERA5 model covariates into the source DB before regathering ARD. Currently supports targets mapped from modis_ndvi and configured ERA5 variables.
    prepare_data_only
        Stop after ensuring source rasters and ARD rows exist. Use this before confoundry.causal_holdout_validation for the actual unseen-year causal model validation.
    output_dir
        Output directory. Defaults inside the experiment directory.

    Returns
    -------
    Path
        Return the output directory or report path; write the configured scientific artifacts.
    """
    config_path = Path(config_path) if config_path is not None else None
    if graph_window_size is not None and (graph_window_size < 0):
        raise ValueError(
            "Invalid graph_window_size: outside the supported range or choices"
        )
    if feature_set is not None and (
        feature_set
        not in ["consensus", "raw", "probability", "total_effect", "combined"]
    ):
        raise ValueError("Invalid feature_set: outside the supported range or choices")
    if class_mode is not None and (class_mode not in ["quantile", "zscore"]):
        raise ValueError("Invalid class_mode: outside the supported range or choices")
    if n_quantile_classes is not None and (n_quantile_classes < 2):
        raise ValueError(
            "Invalid n_quantile_classes: outside the supported range or choices"
        )
    if z_threshold is not None and (z_threshold < 0.0):
        raise ValueError("Invalid z_threshold: outside the supported range or choices")
    if min_class_samples is not None and (min_class_samples < 2):
        raise ValueError(
            "Invalid min_class_samples: outside the supported range or choices"
        )
    if block_size_km is not None and (block_size_km < 1.0):
        raise ValueError(
            "Invalid block_size_km: outside the supported range or choices"
        )
    if folds is not None and (folds < 2):
        raise ValueError("Invalid folds: outside the supported range or choices")
    if classifier_name is not None and (
        classifier_name not in ["random_forest", "logistic"]
    ):
        raise ValueError(
            "Invalid classifier_name: outside the supported range or choices"
        )
    if trees is not None and (trees < 10):
        raise ValueError("Invalid trees: outside the supported range or choices")
    output_dir = Path(output_dir) if output_dir is not None else None
    if top_features is not None and (top_features < 1):
        raise ValueError("Invalid top_features: outside the supported range or choices")
    config = read_config(config_path)
    experiment_dir = config_path.parent
    experiment_name = str(config["name"])
    target_variable = str(
        target_variable
        or config.get("reference_var")
        or ("ndvi" if "ndvi" in configured_column_names(config) else "")
    )
    if not target_variable:
        raise ValueError("Could not infer target variable. Pass --target-variable.")

    ard_db = experiment_dir / f"{experiment_name}_ard.duckdb"
    source_db = experiment_dir / f"{experiment_name}_source_db.duckdb"
    graph_db = experiment_dir / f"{experiment_name}_graphs.duckdb"
    output_dir = (
        output_dir
        if output_dir is not None
        else experiment_dir / f"future_{target_variable}_prediction"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_db = output_dir / f"{experiment_name}_future_{target_variable}.duckdb"

    require_files([ard_db, graph_db])
    available = table_columns(ard_db, experiment_name)
    required_cols = {"row", "col", "year", "month", "x", "y", target_variable}
    missing_cols = required_cols - available
    if missing_cols:
        raise ValueError(
            f"ARD table is missing required columns: {sorted(missing_cols)}"
        )

    ensure_evaluation_year(
        config_path=config_path,
        config=config,
        ard_db=ard_db,
        source_db=source_db,
        table=experiment_name,
        target_variable=target_variable,
        evaluation_year=evaluation_year,
        target_months=target_months,
        regather_if_missing=regather_if_missing,
        download_if_missing=download_if_missing,
    )
    if prepare_data_only:
        report("Data preparation complete.")
        return output_dir

    report(
        "Using existing graph DB. Ensure it was produced without the "
        f"evaluation year {evaluation_year}."
    )

    report("Loading historical graph rows...")
    graph_rows = load_graph_rows(graph_db, graph_table)
    graph_features, graph_columns, graph_variables = build_graph_features(
        graph_rows=graph_rows,
        feature_set=feature_set,
        excluded_variables=set(excluded_variables),
    )

    report("Computing held-out-year NDVI anomaly target...")
    targets = load_ndvi_anomaly_targets(
        ard_db=ard_db,
        table=experiment_name,
        target_variable=target_variable,
        evaluation_year=evaluation_year,
        baseline_start_year=baseline_start_year,
        baseline_end_year=baseline_end_year,
        months=target_months,
    )
    targets = assign_target_classes(
        targets,
        class_mode=class_mode,
        n_quantile_classes=n_quantile_classes,
        z_threshold=z_threshold,
    )

    samples = graph_features.merge(
        targets,
        on=["row", "col"],
        how="inner",
        validate="one_to_one",
    )
    class_counts = samples["target_class"].value_counts()
    retained_classes = class_counts[class_counts >= min_class_samples].index
    samples = samples[samples["target_class"].isin(retained_classes)].copy()
    if samples["target_class"].nunique() < 2:
        raise ValueError(
            "Fewer than two target classes remain after --min-class-samples."
        )

    samples = add_spatial_blocks(samples, block_size_km)
    samples = samples.sort_values(["row", "col"]).reset_index(drop=True)
    samples.insert(0, "sample_id", np.arange(1, len(samples) + 1))

    raw_columns: list[str] = []
    if raw_baseline:
        raw_variables = [
            name
            for name in configured_column_names(config)
            if name not in set(excluded_variables)
        ]
        raw_features, raw_columns = compute_historical_raw_features(
            ard_db=ard_db,
            table=experiment_name,
            graph_pixels=samples[["row", "col"]],
            variables=raw_variables,
            graph_window_size=graph_window_size,
            evaluation_year=evaluation_year,
        )
        samples = samples.merge(
            raw_features,
            on=["row", "col"],
            how="left",
            validate="one_to_one",
        )

    labels = samples["target_class"].astype(str)
    groups = samples["spatial_block"].astype(str)
    feasible_folds = choose_number_of_folds(labels, groups, folds)
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    try:
        splitter = StratifiedGroupKFold(
            n_splits=feasible_folds,
            shuffle=True,
            random_state=seed,
        )
        splits = list(splitter.split(samples[graph_columns], labels, groups))
    except ValueError:
        report("Falling back to GroupKFold.")
        splitter = GroupKFold(n_splits=feasible_folds)
        splits = list(splitter.split(samples[graph_columns], labels, groups))

    classifier = make_classifier(classifier_name, seed, trees, workers)
    model_specs: list[tuple[str, Any, list[str]]] = [
        ("majority", DummyClassifier(strategy="most_frequent"), graph_columns),
        ("graph", classifier, graph_columns),
    ]
    if raw_columns:
        model_specs.extend(
            [
                ("raw", classifier, raw_columns),
                ("graph_plus_raw", classifier, graph_columns + raw_columns),
            ]
        )

    metrics_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []
    for model_name, model, feature_columns in model_specs:
        report(f"Evaluating {model_name}...")
        model_metrics, model_predictions = evaluate_model(
            model_name=model_name,
            model=model,
            features=samples,
            feature_columns=feature_columns,
            labels=labels,
            groups=groups,
            splits=splits,
        )
        metrics_parts.append(model_metrics)
        prediction_parts.append(model_predictions)

    metrics = pd.concat(metrics_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    prediction_metadata = samples[
        [
            "row",
            "col",
            "target_class",
            "ndvi_anomaly",
            "ndvi_anomaly_z",
            "evaluation_value",
            "climatology_mean",
            "spatial_block",
        ]
    ].reset_index(names="sample_index")
    predictions = predictions.merge(
        prediction_metadata.rename(columns={"target_class": "label"}),
        left_on=["sample_index", "true_class"],
        right_on=["sample_index", "label"],
        how="left",
        validate="many_to_one",
    )

    final_model, graph_importance = fit_final_model_and_importance(
        model=classifier,
        features=samples,
        feature_columns=graph_columns,
        labels=labels,
    )

    class_summary = (
        samples.groupby("target_class", as_index=False)
        .agg(
            n_samples=("sample_id", "size"),
            n_spatial_blocks=("spatial_block", "nunique"),
            mean_anomaly=("ndvi_anomaly", "mean"),
            mean_anomaly_z=("ndvi_anomaly_z", "mean"),
        )
        .sort_values("target_class")
    )

    con = duckdb.connect(output_db)
    try:
        write_dataframe_table(con, samples, "future_prediction_samples")
        write_dataframe_table(con, metrics, "cv_metrics")
        write_dataframe_table(con, predictions, "cv_predictions")
        write_dataframe_table(con, graph_importance, "graph_feature_importance")
        write_dataframe_table(con, class_summary, "class_summary")
    finally:
        con.close()

    samples.to_csv(output_dir / "future_prediction_samples.csv", index=False)
    metrics.to_csv(output_dir / "cv_metrics.csv", index=False)
    predictions.to_csv(output_dir / "cv_predictions.csv", index=False)
    graph_importance.to_csv(output_dir / "graph_feature_importance.csv", index=False)
    class_summary.to_csv(output_dir / "class_summary.csv", index=False)
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": graph_columns,
            "class_names": sorted(labels.unique()),
            "graph_variables": graph_variables,
            "metadata": {
                "evaluation_year": evaluation_year,
                "target_variable": target_variable,
                "target_months": list(target_months),
                "class_mode": class_mode,
                "feature_set": feature_set,
                "graph_window_size": graph_window_size,
            },
        },
        output_dir / "graph_future_ndvi_classifier.joblib",
    )

    plot_metrics(metrics, output_dir / "cv_metrics_future_ndvi.png")
    plot_feature_importance(
        graph_importance,
        output_dir / "feature_importance_graph.png",
        top_n=top_features,
    )
    class_names = sorted(labels.unique())
    for model_name, _, _ in model_specs:
        plot_confusion(
            predictions=predictions,
            class_names=class_names,
            model_name=model_name,
            output_path=output_dir / f"confusion_matrix_{model_name}.png",
        )
    plot_anomaly_map(samples, output_dir / "future_ndvi_anomaly_map.png")

    report("")
    report("Future NDVI prediction experiment complete.")
    report(f"Samples: {len(samples):,}")
    report(f"Classes: {', '.join(sorted(labels.unique()))}")
    report(f"Output directory: {output_dir}")
    report(f"Output database: {output_db}")
    return output_dir
