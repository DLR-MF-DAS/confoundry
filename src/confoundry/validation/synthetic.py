"""Validate single-pixel VAR--LiNGAM recovery with synthetic time series.

The stored graph for one pixel is treated as the data-generating model.  The
command resamples that pixel's estimated structural errors, simulates a stable
structural VAR process, adds the stored monthly seasonal cycle and linear
trend, and then reruns residualization and VAR--LiNGAM.  Repeating this process
measures how accurately a 240-month record recovers a known graph.

This is a parameter-recovery (simulation) check.  It can detect implementation
errors and finite-sample limitations, but it cannot establish that the graph
estimated from the real observations is the true environmental causal graph.
"""

from __future__ import annotations

from confoundry._progress import report


import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


import duckdb
import lingam
import matplotlib
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed


import matplotlib.pyplot as plt  # noqa: E402

from confoundry._io import ensure_identifier, require_files
from confoundry.causal.diagnostics import (
    fit_reduced_form_var,
    structural_residuals_for_graph,
)
from confoundry.causal.discovery import make_prior_knowledge
from confoundry.causal.residualization import (
    design_columns,
    design_matrix,
    residualize_group,
)
from confoundry.causal.dynamics import (
    dynamic_effect_matrices,
    reduced_form_matrices,
    stability_radius,
)


NOISE_MODES = ("empirical-independent", "empirical-joint", "gaussian-independent")
SERIES_DIAGNOSTIC_MAX_LAG = 12
MARGINAL_DIAGNOSTICS = (
    "standard_deviation",
    "iqr",
    "skewness",
    "excess_kurtosis",
    "q05",
    "q95",
)


@dataclass(frozen=True)
class SourceModel:
    """Parameters and observations needed for the simulation experiment."""

    row: int
    col: int
    labels: tuple[str, ...]
    raw_variables: tuple[str, ...]
    dates: pd.DataFrame
    original_residuals: np.ndarray
    contemporaneous: np.ndarray
    lagged: np.ndarray
    innovation_pool: np.ndarray
    residualization_models: pd.DataFrame
    true_baseline: np.ndarray
    global_start_month_index: int
    suffix: str
    expected_suffix: str
    seasonal_model: str
    include_trend: bool
    fit_end_year: int | None


def read_config(config_path: Path) -> dict[str, Any]:
    """Read and minimally validate a generated residual-series config."""
    with config_path.open("r", encoding="utf-8") as fd:
        config = yaml.safe_load(fd) or {}
    if not isinstance(config, dict) or "name" not in config or "columns" not in config:
        raise ValueError("Config must contain 'name' and 'columns'.")
    return config


def resolve_path(base_dir: Path, value: str | Path | None, default: Path) -> Path:
    """Resolve a config or command-line path in the same way as production."""
    if value is None:
        return default
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    try:
        cwd_path.resolve().relative_to(base_dir.resolve())
    except ValueError:
        return base_dir / path
    return cwd_path


def parse_matrix(value: Any, name: str, ndim: int) -> np.ndarray:
    """Parse and validate a JSON matrix or tensor."""
    parsed = json.loads(value) if isinstance(value, str) else value
    array = np.asarray(parsed, dtype=float)
    if array.ndim != ndim:
        raise ValueError(
            f"{name} must have {ndim} dimensions, got shape {array.shape}."
        )
    return array


def one_graph_row(
    db_path: Path,
    table: str,
    row: int,
    col: int,
) -> dict[str, Any]:
    """Load exactly one stored graph row."""
    con = duckdb.connect(db_path, read_only=True)
    try:
        frame = con.execute(
            f"SELECT * FROM {ensure_identifier(table)} WHERE row = ? AND col = ?",
            [row, col],
        ).fetchdf()
    finally:
        con.close()
    if frame.empty:
        raise ValueError(
            f"Pixel (row={row}, col={col}) is absent from {db_path}::{table}."
        )
    if len(frame) != 1:
        raise ValueError(
            f"Expected one graph for pixel ({row}, {col}), found {len(frame)}."
        )
    result = frame.iloc[0].to_dict()
    if str(result.get("model_type", "")).lower() != "varlingam":
        raise ValueError("The selected graph is not a VAR-LiNGAM graph.")
    return result


def monthly_calendar(start_year: int, start_month: int, n_samples: int) -> pd.DataFrame:
    """Create an uninterrupted monthly calendar."""
    start = int(start_year) * 12 + int(start_month) - 1
    absolute = start + np.arange(int(n_samples))
    months = absolute % 12 + 1
    angle = 2.0 * np.pi * (months - 1) / 12.0
    return pd.DataFrame(
        {
            "row": np.zeros(n_samples, dtype=int),
            "col": np.zeros(n_samples, dtype=int),
            "year": absolute // 12,
            "month": months,
            "month_sin": np.sin(angle),
            "month_cos": np.cos(angle),
        }
    )


def _consistent_value(values: pd.Series, name: str) -> Any:
    non_missing = values.dropna().unique()
    if len(non_missing) != 1:
        raise ValueError(
            f"Residualization field {name!r} is not consistent across variables: {non_missing.tolist()}."
        )
    return non_missing[0]


def stored_baseline(
    calendar: pd.DataFrame,
    model_rows: pd.DataFrame,
    labels: Sequence[str],
    global_start_month_index: int,
) -> np.ndarray:
    """Evaluate the stored deterministic baseline for each residual variable."""
    frame = calendar.copy()
    absolute = frame["year"].astype(int) * 12 + frame["month"].astype(int) - 1
    frame["_residual_time_index"] = absolute - int(global_start_month_index)
    model_lookup = model_rows.set_index("residual_column", drop=False)
    values: list[np.ndarray] = []
    for label in labels:
        record = model_lookup.loc[label]
        coefficients = json.loads(str(record["coefficients_json"]))
        seasonal_model = str(record["seasonal_model"])
        include_trend = bool(record["include_trend"])
        names = ["intercept", *design_columns(include_trend, seasonal_model)]
        missing = [name for name in names if name not in coefficients]
        if missing:
            raise ValueError(
                f"Stored residualization coefficients for {label!r} lack {missing}."
            )
        matrix = design_matrix(
            frame,
            seasonal_model=seasonal_model,
            include_trend=include_trend,
            time_center=float(record["time_center_month_index"]),
        )
        beta = np.asarray([coefficients[name] for name in names], dtype=float)
        values.append(matrix @ beta)
    return np.column_stack(values)


def load_source_model(
    *,
    input_db: Path,
    input_table: str,
    model_table: str,
    graph_db: Path,
    graph_table: str,
    row: int,
    col: int,
    config: Mapping[str, Any],
    n_samples: int,
) -> SourceModel:
    """Load one fitted graph, its source series, and deterministic models."""
    graph = one_graph_row(graph_db, graph_table, row, col)
    labels = tuple(json.loads(str(graph["variable_names_json"])))
    contemporaneous = parse_matrix(graph["adjacency_raw_json"], "adjacency_raw_json", 2)
    lagged = parse_matrix(
        graph["adjacency_lagged_raw_json"],
        "adjacency_lagged_raw_json",
        3,
    )
    if (
        contemporaneous.shape != (len(labels), len(labels))
        or lagged.shape[1:] != contemporaneous.shape
    ):
        raise ValueError("Stored graph matrices do not match variable_names_json.")

    selected = ", ".join(
        ["year", "month", *[ensure_identifier(label) for label in labels]]
    )
    con = duckdb.connect(input_db, read_only=True)
    try:
        source = con.execute(
            f"SELECT {selected} FROM {ensure_identifier(input_table)} "
            "WHERE row = ? AND col = ? ORDER BY year, month",
            [row, col],
        ).fetchdf()
        global_start = con.execute(
            f"SELECT min(year * 12 + month - 1) FROM {ensure_identifier(input_table)}"
        ).fetchone()[0]
        models = con.execute(
            f"SELECT * FROM {ensure_identifier(model_table)} WHERE row = ? AND col = ?",
            [row, col],
        ).fetchdf()
    finally:
        con.close()

    source = source.dropna(subset=list(labels)).reset_index(drop=True)
    if len(source) <= lagged.shape[0]:
        raise ValueError("The selected pixel has too few complete observations.")
    absolute = source["year"].astype(int) * 12 + source["month"].astype(int)
    if len(absolute) > 1 and not np.all(np.diff(absolute) == 1):
        raise ValueError("The selected pixel does not have consecutive months.")

    models = models[models["residual_column"].isin(labels)].copy()
    missing_models = sorted(set(labels) - set(models["residual_column"]))
    if missing_models:
        raise ValueError(
            "Residualization models are missing for: " + ", ".join(missing_models)
        )
    if models["residual_column"].duplicated().any():
        raise ValueError("Residualization model rows are not unique by variable.")
    bad_status = models.loc[models["status"] != "fit", ["residual_column", "status"]]
    if not bad_status.empty:
        raise ValueError(
            "Selected pixel has unsuccessful residualization models: "
            + bad_status.to_dict(orient="records").__repr__()
        )

    model_lookup = models.set_index("residual_column")
    raw_variables = tuple(str(model_lookup.loc[label, "variable"]) for label in labels)
    residualization = config.get("residualization") or {}
    suffix = str(residualization.get("suffix", "_resid"))
    expected_suffix = str(residualization.get("expected_suffix", "_seasonal_trend"))
    if tuple(f"{variable}{suffix}" for variable in raw_variables) != labels:
        raise ValueError(
            f"Residual labels cannot be reproduced from the stored raw-variable names and suffix {suffix!r}."
        )

    source_values = source[list(labels)].to_numpy(dtype=float)
    structural_errors, _ = structural_residuals_for_graph(
        source_values,
        contemporaneous,
        graph,
    )
    calendar = monthly_calendar(
        int(source["year"].iloc[0]),
        int(source["month"].iloc[0]),
        n_samples,
    )
    calendar["row"] = row
    calendar["col"] = col
    baseline = stored_baseline(calendar, models, labels, int(global_start))

    fit_end_values = models["fit_end_year"].dropna().unique()
    if len(fit_end_values) > 1:
        raise ValueError("fit_end_year differs across residualization models.")
    fit_end_year = int(fit_end_values[0]) if len(fit_end_values) else None
    return SourceModel(
        row=row,
        col=col,
        labels=labels,
        raw_variables=raw_variables,
        dates=calendar,
        original_residuals=source_values,
        contemporaneous=contemporaneous,
        lagged=lagged,
        innovation_pool=structural_errors,
        residualization_models=models,
        true_baseline=baseline,
        global_start_month_index=int(global_start),
        suffix=suffix,
        expected_suffix=expected_suffix,
        seasonal_model=str(
            _consistent_value(models["seasonal_model"], "seasonal_model")
        ),
        include_trend=bool(_consistent_value(models["include_trend"], "include_trend")),
        fit_end_year=fit_end_year,
    )


def draw_innovations(
    pool: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    """Draw centered structural errors under an explicit simulation assumption."""
    values = np.asarray(pool, dtype=float)
    centered = values - np.mean(values, axis=0, keepdims=True)
    n_pool, n_variables = centered.shape
    if mode == "empirical-independent":
        indices = rng.integers(0, n_pool, size=(n_draws, n_variables))
        return centered[indices, np.arange(n_variables)]
    if mode == "empirical-joint":
        return centered[rng.integers(0, n_pool, size=n_draws)]
    if mode == "gaussian-independent":
        scales = np.std(centered, axis=0, ddof=1)
        if np.any(scales <= 0.0):
            raise ValueError("Cannot draw Gaussian shocks from a constant innovation.")
        return rng.normal(size=(n_draws, n_variables)) * scales
    raise ValueError(f"Unknown innovation mode: {mode!r}")


def innovation_moments(pool: np.ndarray, labels: Sequence[str]) -> pd.DataFrame:
    """Describe the empirical structural-error marginals used for simulation."""
    values = np.asarray(pool, dtype=float)
    rows: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        column = values[:, index]
        centered = column - np.mean(column)
        standard_deviation = float(np.std(centered, ddof=1))
        if standard_deviation > 0.0:
            standardized = centered / standard_deviation
            skewness = float(np.mean(standardized**3))
            excess_kurtosis = float(np.mean(standardized**4) - 3.0)
        else:
            skewness = math.nan
            excess_kurtosis = math.nan
        rows.append(
            {
                "variable": label,
                "n": len(column),
                "mean": float(np.mean(column)),
                "standard_deviation": standard_deviation,
                "skewness": skewness,
                "excess_kurtosis": excess_kurtosis,
            }
        )
    return pd.DataFrame(rows)


def simulate_structural_var(
    contemporaneous: np.ndarray,
    lagged: np.ndarray,
    innovation_pool: np.ndarray,
    *,
    n_samples: int,
    burnin: int,
    rng: np.random.Generator,
    noise_mode: str,
) -> np.ndarray:
    """Simulate ``x_t = B0 x_t + sum(B_l x_{t-l}) + e_t``."""
    b0 = np.asarray(contemporaneous, dtype=float)
    blags = np.asarray(lagged, dtype=float)
    total = int(n_samples) + int(burnin)
    errors = draw_innovations(innovation_pool, total, rng, noise_mode)
    values = np.zeros_like(errors)
    multiplier = np.linalg.inv(np.eye(b0.shape[0]) - b0)
    for time_index in range(total):
        lagged_part = np.zeros(b0.shape[0], dtype=float)
        for lag_index, matrix in enumerate(blags, start=1):
            if time_index >= lag_index:
                lagged_part += matrix @ values[time_index - lag_index]
        values[time_index] = multiplier @ (lagged_part + errors[time_index])
    return values[burnin:]


def residualize_synthetic_frame(
    raw_frame: pd.DataFrame,
    source: SourceModel,
    *,
    min_fit_samples: int,
    min_month_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the production residualization fit to one synthetic pixel."""
    result = raw_frame.sort_values(["year", "month"]).reset_index(drop=True).copy()
    absolute = result["year"].astype(int) * 12 + result["month"].astype(int) - 1
    result["_residual_time_index"] = absolute - source.global_start_month_index
    for variable in source.raw_variables:
        result[f"{variable}{source.suffix}"] = np.nan
        result[f"{variable}{source.expected_suffix}"] = np.nan
    records = residualize_group(
        result=result,
        row_index=result.index,
        variables=source.raw_variables,
        fit_end_year=source.fit_end_year,
        min_fit_samples=min_fit_samples,
        min_month_samples=min_month_samples,
        suffix=source.suffix,
        expected_suffix=source.expected_suffix,
        include_trend=source.include_trend,
        seasonal_model=source.seasonal_model,
    )
    models = pd.DataFrame(records)
    bad = models.loc[models["status"] != "fit", ["variable", "status"]]
    if not bad.empty:
        raise RuntimeError(
            f"Synthetic residualization failed: {bad.to_dict('records')}"
        )
    return result, models


def fit_varlingam_point(
    values: np.ndarray,
    *,
    labels: Sequence[str],
    n_lags: int,
    criterion: str | None,
    prune: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the same point-estimate VAR--LiNGAM model used in production."""
    prior = make_prior_knowledge(labels, {label: 0 for label in labels})
    instantaneous = lingam.DirectLiNGAM(prior_knowledge=prior, random_state=0)
    model = lingam.VARLiNGAM(
        lags=n_lags,
        criterion=criterion,
        prune=prune,
        lingam_model=instantaneous,
        random_state=0,
    )
    model.fit(np.asarray(values, dtype=float))
    matrices = np.asarray(model.adjacency_matrices_, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1:] != (len(labels), len(labels)):
        raise RuntimeError(f"Unexpected fitted adjacency shape: {matrices.shape}")
    if len(matrices) != n_lags + 1:
        raise RuntimeError(
            f"VAR-LiNGAM returned {len(matrices) - 1} lags; expected {n_lags}."
        )
    return matrices[0], matrices[1:]


def correlation_or_nan(left: np.ndarray, right: np.ndarray) -> float:
    """Return Pearson correlation, or NaN when either input is constant."""
    if len(left) < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def support_metrics(
    true: np.ndarray, estimated: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compare known and recovered coefficient support and signs."""
    truth = np.abs(true) >= threshold
    found = np.abs(estimated) >= threshold
    tp = int(np.sum(truth & found))
    fp = int(np.sum(~truth & found))
    fn = int(np.sum(truth & ~found))
    tn = int(np.sum(~truth & ~found))
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else math.nan
    )
    both = truth & found
    sign_agreement = (
        float(np.mean(np.sign(true[both]) == np.sign(estimated[both])))
        if np.any(both)
        else math.nan
    )
    return {
        "true_edges": int(np.sum(truth)),
        "recovered_edges": int(np.sum(found)),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sign_agreement": sign_agreement,
        "structural_hamming_distance": fp + fn,
    }


def temporal_correlation_metrics(
    innovations: np.ndarray, max_lag: int = 12
) -> dict[str, float]:
    """Summarize remaining within- and cross-variable innovation correlations."""
    values = np.asarray(innovations, dtype=float)
    max_auto = 0.0
    max_cross = 0.0
    for lag in range(1, min(max_lag, len(values) - 1) + 1):
        left = values[lag:]
        right = values[:-lag]
        for child in range(values.shape[1]):
            for parent in range(values.shape[1]):
                correlation = correlation_or_nan(left[:, child], right[:, parent])
                if not np.isfinite(correlation):
                    continue
                if child == parent:
                    max_auto = max(max_auto, abs(correlation))
                else:
                    max_cross = max(max_cross, abs(correlation))
    return {
        "innovation_max_abs_autocorrelation_lags_1_to_12": max_auto,
        "innovation_max_abs_crosslag_correlation_lags_1_to_12": max_cross,
    }


def longest_true_run(mask: np.ndarray) -> int:
    """Return the longest consecutive run of true values."""
    longest = 0
    current = 0
    for value in np.asarray(mask, dtype=bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def recovery_time_after_minimum(values: np.ndarray) -> float:
    """Return months from the series minimum to the next non-negative value."""
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    if not np.any(finite):
        return math.nan
    minimum_index = int(np.nanargmin(array))
    future = np.flatnonzero(array[minimum_index + 1 :] >= 0.0)
    return float(future[0] + 1) if len(future) else math.nan


def series_diagnostic_records(
    values: np.ndarray,
    labels: Sequence[str],
    *,
    replicate: int,
    series: str,
    max_lag: int = SERIES_DIAGNOSTIC_MAX_LAG,
    target: str | None = None,
    lower_tail_threshold: float | None = None,
) -> pd.DataFrame:
    """Describe one real or synthetic residual time series in long form."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(labels):
        raise ValueError("values must have shape (n_samples, len(labels))")
    if max_lag < 1:
        raise ValueError("max_lag must be at least one")

    rows: list[dict[str, Any]] = []

    def append(
        group: str,
        diagnostic: str,
        variable: str,
        value: float,
        *,
        paired_variable: str = "",
        lag: int = -1,
    ) -> None:
        rows.append(
            {
                "replicate": int(replicate),
                "series": series,
                "diagnostic_group": group,
                "diagnostic": diagnostic,
                "variable": variable,
                "paired_variable": paired_variable,
                "lag": int(lag),
                "value": float(value),
            }
        )

    for index, label in enumerate(labels):
        column = array[:, index]
        column = column[np.isfinite(column)]
        if not len(column):
            continue
        mean = float(np.mean(column))
        standard_deviation = (
            float(np.std(column, ddof=1)) if len(column) > 1 else math.nan
        )
        if np.isfinite(standard_deviation) and standard_deviation > 0.0:
            standardized = (column - mean) / standard_deviation
            skewness = float(np.mean(standardized**3))
            excess_kurtosis = float(np.mean(standardized**4) - 3.0)
        else:
            skewness = math.nan
            excess_kurtosis = math.nan
        quantiles = np.quantile(column, [0.05, 0.25, 0.50, 0.75, 0.95])
        marginal_values = {
            "mean": mean,
            "standard_deviation": standard_deviation,
            "minimum": float(np.min(column)),
            "q05": float(quantiles[0]),
            "q25": float(quantiles[1]),
            "q50": float(quantiles[2]),
            "q75": float(quantiles[3]),
            "q95": float(quantiles[4]),
            "maximum": float(np.max(column)),
            "iqr": float(quantiles[3] - quantiles[1]),
            "skewness": skewness,
            "excess_kurtosis": excess_kurtosis,
        }
        for diagnostic, value in marginal_values.items():
            append("marginal", diagnostic, str(label), value)

        lags_evaluated = min(int(max_lag), len(column) - 1)
        for lag in range(1, lags_evaluated + 1):
            correlation = correlation_or_nan(column[lag:], column[:-lag])
            append(
                "autocorrelation", "autocorrelation", str(label), correlation, lag=lag
            )

    for left_index, left_label in enumerate(labels):
        for right_index in range(left_index + 1, len(labels)):
            right_label = str(labels[right_index])
            correlation = correlation_or_nan(
                array[:, left_index], array[:, right_index]
            )
            append(
                "contemporaneous_correlation",
                "contemporaneous_correlation",
                str(left_label),
                correlation,
                paired_variable=right_label,
                lag=0,
            )

    lags_evaluated = min(int(max_lag), len(array) - 1)
    for lag in range(1, lags_evaluated + 1):
        current = array[lag:]
        previous = array[:-lag]
        for child_index, child in enumerate(labels):
            for parent_index, parent in enumerate(labels):
                if child_index == parent_index:
                    continue
                correlation = correlation_or_nan(
                    current[:, child_index], previous[:, parent_index]
                )
                append(
                    "crosslag_correlation",
                    "crosslag_correlation",
                    str(child),
                    correlation,
                    paired_variable=str(parent),
                    lag=lag,
                )

    if target is not None and target in labels and lower_tail_threshold is not None:
        target_values = array[:, list(labels).index(target)]
        below = np.isfinite(target_values) & (target_values <= lower_tail_threshold)
        event_values = {
            "months_below_real_q10": float(np.sum(below)),
            "longest_run_below_real_q10": float(longest_true_run(below)),
            "recovery_time_after_minimum": recovery_time_after_minimum(target_values),
        }
        for diagnostic, value in event_values.items():
            append("lower_tail_event", diagnostic, target, value)

    return pd.DataFrame(rows)


def summarize_series_diagnostics(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
) -> pd.DataFrame:
    """Compare real diagnostics with their synthetic simulation distribution."""
    key_columns = [
        "diagnostic_group",
        "diagnostic",
        "variable",
        "paired_variable",
        "lag",
    ]
    real_lookup = real.set_index(key_columns)["value"]
    rows: list[dict[str, Any]] = []
    for keys, frame in synthetic.groupby(key_columns, sort=False, dropna=False):
        if keys not in real_lookup.index:
            continue
        real_value = float(real_lookup.loc[keys])
        values = (
            pd.to_numeric(frame["value"], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
        )
        finite_real = np.isfinite(real_value)
        if len(values):
            q05, median, q95 = np.quantile(values, [0.05, 0.50, 0.95])
            ecdf = float(np.mean(values <= real_value)) if finite_real else math.nan
            lower_tail = (1.0 + float(np.sum(values <= real_value))) / (
                len(values) + 1.0
            )
            upper_tail = (1.0 + float(np.sum(values >= real_value))) / (
                len(values) + 1.0
            )
            simulation_p = (
                min(1.0, 2.0 * min(lower_tail, upper_tail)) if finite_real else math.nan
            )
            contains = bool(q05 <= real_value <= q95) if finite_real else False
        else:
            q05 = median = q95 = ecdf = simulation_p = math.nan
            contains = False
        row = dict(zip(key_columns, keys, strict=True))
        row.update(
            {
                "real_value": real_value,
                "synthetic_n": int(len(values)),
                "synthetic_mean": float(np.mean(values)) if len(values) else math.nan,
                "synthetic_median": float(median),
                "synthetic_q05": float(q05),
                "synthetic_q95": float(q95),
                "real_minus_synthetic_median": (
                    real_value - float(median)
                    if finite_real and np.isfinite(median)
                    else math.nan
                ),
                "synthetic_ecdf_at_real": ecdf,
                "real_inside_synthetic_90pct_envelope": contains,
                "two_sided_simulation_p": simulation_p,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def coefficient_records(
    replicate: int,
    labels: Sequence[str],
    truth_b0: np.ndarray,
    truth_lagged: np.ndarray,
    fitted_b0: np.ndarray,
    fitted_lagged: np.ndarray,
    reference_std: np.ndarray,
    edge_threshold: float,
) -> pd.DataFrame:
    """Return one long-form row per estimable structural coefficient."""
    truth = np.concatenate([truth_b0[None, :, :], truth_lagged], axis=0)
    fitted = np.concatenate([fitted_b0[None, :, :], fitted_lagged], axis=0)
    records: list[dict[str, Any]] = []
    for lag in range(len(truth)):
        for child, target in enumerate(labels):
            for parent, source in enumerate(labels):
                if lag == 0 and child == parent:
                    continue
                scale = reference_std[parent] / reference_std[child]
                true_value = float(truth[lag, child, parent])
                fitted_value = float(fitted[lag, child, parent])
                records.append(
                    {
                        "replicate": replicate,
                        "lag": lag,
                        "matrix": "contemporaneous" if lag == 0 else f"lag_{lag}",
                        "target": target,
                        "source": source,
                        "true_coefficient": true_value,
                        "estimated_coefficient": fitted_value,
                        "error": fitted_value - true_value,
                        "true_standardized_coefficient": true_value * scale,
                        "estimated_standardized_coefficient": fitted_value * scale,
                        "standardized_error": (fitted_value - true_value) * scale,
                        "true_edge": abs(true_value) >= edge_threshold,
                        "estimated_edge": abs(fitted_value) >= edge_threshold,
                    }
                )
    return pd.DataFrame(records)


def metric_rows(
    replicate: int,
    coefficients: pd.DataFrame,
    *,
    true_radius: float,
    recovered_radius: float,
    innovation_metrics: Mapping[str, float],
    edge_threshold: float,
) -> pd.DataFrame:
    """Calculate coefficient and graph-recovery metrics by matrix scope."""
    scopes: list[tuple[str, pd.DataFrame]] = [("all", coefficients)]
    scopes.extend(
        (name, group) for name, group in coefficients.groupby("matrix", sort=False)
    )
    records: list[dict[str, Any]] = []
    for scope, frame in scopes:
        true = frame["true_coefficient"].to_numpy(dtype=float)
        estimated = frame["estimated_coefficient"].to_numpy(dtype=float)
        standardized_error = frame["standardized_error"].to_numpy(dtype=float)
        true_edge_mask = np.abs(true) >= edge_threshold
        true_edge_error = (estimated - true)[true_edge_mask]
        true_edge_standardized_error = standardized_error[true_edge_mask]
        record: dict[str, Any] = {
            "replicate": replicate,
            "scope": scope,
            "n_coefficients": len(frame),
            "coefficient_bias": float(np.mean(estimated - true)),
            "coefficient_mae": float(np.mean(np.abs(estimated - true))),
            "coefficient_rmse": float(np.sqrt(np.mean((estimated - true) ** 2))),
            "standardized_coefficient_mae": float(np.mean(np.abs(standardized_error))),
            "standardized_coefficient_rmse": float(
                np.sqrt(np.mean(standardized_error**2))
            ),
            "coefficient_correlation": correlation_or_nan(true, estimated),
            "true_edge_coefficient_mae": (
                float(np.mean(np.abs(true_edge_error)))
                if len(true_edge_error)
                else math.nan
            ),
            "true_edge_coefficient_rmse": (
                float(np.sqrt(np.mean(true_edge_error**2)))
                if len(true_edge_error)
                else math.nan
            ),
            "true_edge_standardized_coefficient_mae": (
                float(np.mean(np.abs(true_edge_standardized_error)))
                if len(true_edge_standardized_error)
                else math.nan
            ),
            "true_edge_standardized_coefficient_rmse": (
                float(np.sqrt(np.mean(true_edge_standardized_error**2)))
                if len(true_edge_standardized_error)
                else math.nan
            ),
            "true_stability_radius": true_radius,
            "recovered_stability_radius": recovered_radius,
            "recovered_dynamically_stable": recovered_radius < 1.0,
        }
        record.update(support_metrics(true, estimated, edge_threshold))
        record.update(innovation_metrics)
        records.append(record)
    return pd.DataFrame(records)


def residualization_records(
    replicate: int,
    source: SourceModel,
    fitted_models: pd.DataFrame,
    fitted_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare stored and re-estimated deterministic components."""
    true_lookup = source.residualization_models.set_index("variable")
    fitted_lookup = fitted_models.set_index("variable")
    coefficient_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    for index, (label, variable) in enumerate(
        zip(source.labels, source.raw_variables, strict=True)
    ):
        true_coefficients = json.loads(
            str(true_lookup.loc[variable, "coefficients_json"])
        )
        fitted_coefficients = json.loads(
            str(fitted_lookup.loc[variable, "coefficients_json"])
        )
        for term in true_coefficients:
            true_value = float(true_coefficients[term])
            fitted_value = float(fitted_coefficients[term])
            coefficient_rows.append(
                {
                    "replicate": replicate,
                    "variable": variable,
                    "residual_variable": label,
                    "term": term,
                    "true_coefficient": true_value,
                    "estimated_coefficient": fitted_value,
                    "error": fitted_value - true_value,
                }
            )
        recovered = fitted_frame[f"{variable}{source.expected_suffix}"].to_numpy(
            dtype=float
        )
        truth = source.true_baseline[:, index]
        scale = float(np.std(source.original_residuals[:, index], ddof=1))
        rmse = float(np.sqrt(np.mean((recovered - truth) ** 2)))
        baseline_rows.append(
            {
                "replicate": replicate,
                "variable": variable,
                "residual_variable": label,
                "baseline_bias": float(np.mean(recovered - truth)),
                "baseline_mae": float(np.mean(np.abs(recovered - truth))),
                "baseline_rmse": rmse,
                "baseline_rmse_in_residual_sd": rmse / scale if scale > 0 else math.nan,
            }
        )
    return pd.DataFrame(coefficient_rows), pd.DataFrame(baseline_rows)


def dynamic_records(
    replicate: int,
    labels: Sequence[str],
    target: str,
    truth_b0: np.ndarray,
    truth_lagged: np.ndarray,
    fitted_b0: np.ndarray,
    fitted_lagged: np.ndarray,
    horizon: int,
    reference_values: np.ndarray,
    low_quantile: float,
    high_quantile: float,
) -> pd.DataFrame:
    """Compare known and recovered impulse and cumulative effects."""
    truth, truth_cumulative_matrices, _ = dynamic_effect_matrices(
        truth_b0, truth_lagged, horizon
    )
    estimated, estimated_cumulative_matrices, _ = dynamic_effect_matrices(
        fitted_b0, fitted_lagged, horizon
    )
    target_index = list(labels).index(target)
    target_delta = float(
        np.quantile(reference_values[:, target_index], high_quantile)
        - np.quantile(reference_values[:, target_index], low_quantile)
    )
    records: list[dict[str, Any]] = []
    for source_index, source in enumerate(labels):
        if source == target:
            continue
        source_delta = float(
            np.quantile(reference_values[:, source_index], high_quantile)
            - np.quantile(reference_values[:, source_index], low_quantile)
        )
        scale = source_delta / target_delta if target_delta != 0.0 else math.nan
        for step in range(horizon + 1):
            true_effect = float(truth[step, target_index, source_index])
            estimated_effect = float(estimated[step, target_index, source_index])
            true_cumulative_value = float(
                truth_cumulative_matrices[step, target_index, source_index]
            )
            estimated_cumulative_value = float(
                estimated_cumulative_matrices[step, target_index, source_index]
            )
            records.append(
                {
                    "replicate": replicate,
                    "source": source,
                    "target": target,
                    "horizon": step,
                    "true_effect": true_effect,
                    "estimated_effect": estimated_effect,
                    "effect_error": estimated_effect - true_effect,
                    "true_cumulative_effect": true_cumulative_value,
                    "estimated_cumulative_effect": estimated_cumulative_value,
                    "cumulative_effect_error": (
                        estimated_cumulative_value - true_cumulative_value
                    ),
                    "source_quantile_delta": source_delta,
                    "target_quantile_delta": target_delta,
                    "quantile_scale": scale,
                    "true_scaled_effect": true_effect * scale,
                    "estimated_scaled_effect": estimated_effect * scale,
                    "scaled_effect_error": (estimated_effect - true_effect) * scale,
                    "true_scaled_cumulative_effect": (true_cumulative_value * scale),
                    "estimated_scaled_cumulative_effect": (
                        estimated_cumulative_value * scale
                    ),
                    "scaled_cumulative_effect_error": (
                        estimated_cumulative_value - true_cumulative_value
                    )
                    * scale,
                }
            )
    return pd.DataFrame(records)


def run_replicate(
    replicate: int,
    seed: int,
    source: SourceModel,
    *,
    n_samples: int,
    burnin: int,
    noise_mode: str,
    min_fit_samples: int,
    min_month_samples: int,
    n_lags: int,
    criterion: str | None,
    prune: bool,
    edge_threshold: float,
    horizon: int,
    target: str,
    true_radius: float,
    low_quantile: float,
    high_quantile: float,
) -> dict[str, Any]:
    """Simulate, preprocess, refit, and score one Monte Carlo replicate."""
    try:
        rng = np.random.default_rng(seed)
        latent = simulate_structural_var(
            source.contemporaneous,
            source.lagged,
            source.innovation_pool,
            n_samples=n_samples,
            burnin=burnin,
            rng=rng,
            noise_mode=noise_mode,
        )
        raw = source.dates.copy()
        for index, variable in enumerate(source.raw_variables):
            raw[variable] = source.true_baseline[:, index] + latent[:, index]
        fitted_frame, fitted_models = residualize_synthetic_frame(
            raw,
            source,
            min_fit_samples=min_fit_samples,
            min_month_samples=min_month_samples,
        )
        recovered_values = fitted_frame[list(source.labels)].to_numpy(dtype=float)
        comparison_length = min(len(source.original_residuals), len(recovered_values))
        real_comparison = source.original_residuals[:comparison_length]
        synthetic_comparison = recovered_values[:comparison_length]
        target_index = list(source.labels).index(target)
        lower_tail_threshold = float(
            np.quantile(real_comparison[:, target_index], 0.10)
        )
        series_diagnostics = series_diagnostic_records(
            synthetic_comparison,
            source.labels,
            replicate=replicate,
            series="synthetic",
            target=target,
            lower_tail_threshold=lower_tail_threshold,
        )
        fitted_b0, fitted_lagged = fit_varlingam_point(
            recovered_values,
            labels=source.labels,
            n_lags=n_lags,
            criterion=criterion,
            prune=prune,
        )
        _, reduced_lagged = reduced_form_matrices(fitted_b0, fitted_lagged)
        recovered_radius = stability_radius(reduced_lagged)
        _, reduced_innovations = fit_reduced_form_var(recovered_values, n_lags)
        innovation_metrics = temporal_correlation_metrics(reduced_innovations)
        reference_std = np.std(source.original_residuals, axis=0, ddof=1)
        coefficients = coefficient_records(
            replicate,
            source.labels,
            source.contemporaneous,
            source.lagged,
            fitted_b0,
            fitted_lagged,
            reference_std,
            edge_threshold,
        )
        metrics = metric_rows(
            replicate,
            coefficients,
            true_radius=true_radius,
            recovered_radius=recovered_radius,
            innovation_metrics=innovation_metrics,
            edge_threshold=edge_threshold,
        )
        residualization, baseline = residualization_records(
            replicate, source, fitted_models, fitted_frame
        )
        dynamics = dynamic_records(
            replicate,
            source.labels,
            target,
            source.contemporaneous,
            source.lagged,
            fitted_b0,
            fitted_lagged,
            horizon,
            source.original_residuals,
            low_quantile,
            high_quantile,
        )
        example = None
        if replicate == 0:
            example = raw[["row", "col", "year", "month"]].copy()
            for index, (label, variable) in enumerate(
                zip(source.labels, source.raw_variables, strict=True)
            ):
                example[f"{label}__simulated_before_residualization"] = latent[:, index]
                example[f"{label}__recovered_residual"] = recovered_values[:, index]
                example[f"{variable}__true_baseline"] = source.true_baseline[:, index]
                example[f"{variable}__recovered_baseline"] = fitted_frame[
                    f"{variable}{source.expected_suffix}"
                ].to_numpy(dtype=float)
                example[f"{variable}__synthetic_raw"] = raw[variable]
        return {
            "status": {
                "replicate": replicate,
                "seed": seed,
                "status": "fit",
                "error": None,
            },
            "coefficients": coefficients,
            "metrics": metrics,
            "residualization": residualization,
            "baseline": baseline,
            "dynamics": dynamics,
            "series_diagnostics": series_diagnostics,
            "example": example,
        }
    except Exception as exc:  # retain failed replicate details in the audit output
        return {
            "status": {
                "replicate": replicate,
                "seed": seed,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            },
            "coefficients": None,
            "metrics": None,
            "residualization": None,
            "baseline": None,
            "dynamics": None,
            "series_diagnostics": None,
            "example": None,
        }


def concatenate_results(results: Sequence[Mapping[str, Any]], key: str) -> pd.DataFrame:
    """Concatenate non-empty data frames from successful replicates."""
    frames = [result[key] for result in results if result.get(key) is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize Monte Carlo metrics with robust quantiles."""
    value_columns = [
        "coefficient_bias",
        "coefficient_mae",
        "coefficient_rmse",
        "standardized_coefficient_mae",
        "standardized_coefficient_rmse",
        "coefficient_correlation",
        "true_edge_coefficient_mae",
        "true_edge_coefficient_rmse",
        "true_edge_standardized_coefficient_mae",
        "true_edge_standardized_coefficient_rmse",
        "precision",
        "recall",
        "f1",
        "sign_agreement",
        "structural_hamming_distance",
        "recovered_stability_radius",
        "recovered_dynamically_stable",
        "innovation_max_abs_autocorrelation_lags_1_to_12",
        "innovation_max_abs_crosslag_correlation_lags_1_to_12",
    ]
    rows: list[dict[str, Any]] = []
    for scope, frame in metrics.groupby("scope", sort=False):
        for metric in value_columns:
            values = (
                pd.to_numeric(frame[metric], errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )
            if not len(values):
                continue
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "q05": float(np.quantile(values, 0.05)),
                    "q95": float(np.quantile(values, 0.95)),
                }
            )
    return pd.DataFrame(rows)


def save_figure(figure: plt.Figure, output_dir: Path, stem: str, dpi: int) -> None:
    """Write publication and preview versions of a figure."""
    figure.savefig(output_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_coefficient_recovery(
    coefficients: pd.DataFrame, output_dir: Path, dpi: int
) -> None:
    """Plot known coefficients against median recovered coefficients."""
    grouped = (
        coefficients.groupby(["matrix", "target", "source"], sort=False)
        .agg(
            truth=("true_standardized_coefficient", "first"),
            median=("estimated_standardized_coefficient", "median"),
            q05=("estimated_standardized_coefficient", lambda x: x.quantile(0.05)),
            q95=("estimated_standardized_coefficient", lambda x: x.quantile(0.95)),
        )
        .reset_index()
    )
    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    colors = plt.get_cmap("tab10")
    for color_index, (matrix, frame) in enumerate(
        grouped.groupby("matrix", sort=False)
    ):
        axis.vlines(
            frame["truth"],
            frame["q05"],
            frame["q95"],
            color=colors(color_index),
            alpha=0.25,
            linewidth=0.8,
        )
        axis.scatter(
            frame["truth"],
            frame["median"],
            s=22,
            alpha=0.75,
            label=matrix,
            color=colors(color_index),
        )
    limits = np.asarray(
        [
            grouped[["truth", "q05", "q95"]].min().min(),
            grouped[["truth", "q05", "q95"]].max().max(),
        ]
    )
    padding = max(0.05, 0.05 * float(np.ptp(limits)))
    axis.plot(
        limits + [-padding, padding],
        limits + [-padding, padding],
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="perfect recovery",
    )
    axis.set_xlim(limits[0] - padding, limits[1] + padding)
    axis.set_ylim(limits[0] - padding, limits[1] + padding)
    axis.axhline(0.0, color="0.8", linewidth=0.7)
    axis.axvline(0.0, color="0.8", linewidth=0.7)
    axis.set_xlabel("Known standardized coefficient")
    axis.set_ylabel("Median recovered standardized coefficient")
    axis.set_title("Single-pixel synthetic coefficient recovery")
    axis.legend(frameon=False, ncol=2)
    axis.grid(alpha=0.15)
    save_figure(figure, output_dir, "coefficient_recovery", dpi)


def plot_recovery_metrics(metrics: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    """Plot overall graph-support recovery distributions."""
    overall = metrics[metrics["scope"] == "all"]
    names = ["precision", "recall", "f1", "sign_agreement"]
    values = [pd.to_numeric(overall[name], errors="coerce").dropna() for name in names]
    figure, axis = plt.subplots(figsize=(7.2, 4.7))
    axis.boxplot(
        values,
        tick_labels=["Precision", "Recall", "F1", "Sign agreement"],
        showfliers=False,
    )
    axis.set_ylim(-0.02, 1.02)
    axis.set_ylabel("Fraction")
    axis.set_title("Known-edge recovery across synthetic replicates")
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output_dir, "graph_support_recovery", dpi)


def plot_dynamic_recovery(
    dynamics: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    *,
    cumulative: bool = False,
) -> None:
    """Plot known and recovered target responses for every source variable."""
    true_column = (
        "true_scaled_cumulative_effect" if cumulative else "true_scaled_effect"
    )
    estimated_column = (
        "estimated_scaled_cumulative_effect"
        if cumulative
        else "estimated_scaled_effect"
    )
    sources = list(dict.fromkeys(dynamics["source"].astype(str)))
    n_columns = 2
    n_rows = math.ceil(len(sources) / n_columns)
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(11.0, 3.2 * n_rows), sharex=True
    )
    axes_array = np.atleast_1d(axes).ravel()
    for axis, source in zip(axes_array, sources, strict=False):
        frame = dynamics[dynamics["source"] == source]
        summary = frame.groupby("horizon").agg(
            truth=(true_column, "first"),
            median=(estimated_column, "median"),
            q05=(estimated_column, lambda x: x.quantile(0.05)),
            q95=(estimated_column, lambda x: x.quantile(0.95)),
        )
        horizon = summary.index.to_numpy(dtype=int)
        axis.fill_between(
            horizon,
            summary["q05"],
            summary["q95"],
            color="#4C78A8",
            alpha=0.22,
            label="recovered 5--95%",
        )
        axis.plot(
            horizon,
            summary["median"],
            color="#4C78A8",
            marker="o",
            markersize=3,
            label="recovered median",
        )
        axis.plot(
            horizon,
            summary["truth"],
            color="#E45756",
            linestyle="--",
            linewidth=1.8,
            label="known effect",
        )
        axis.axhline(0.0, color="0.55", linewidth=0.7)
        axis.set_title(source)
        axis.set_ylabel(
            "IQR-scaled cumulative effect"
            if cumulative
            else "IQR-scaled dynamic effect"
        )
        axis.grid(alpha=0.15)
    for axis in axes_array[-n_columns:]:
        axis.set_xlabel("Horizon (months)")
    for axis in axes_array[len(sources) :]:
        axis.set_visible(False)
    if sources:
        axes_array[0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        "Recovery of target cumulative effects"
        if cumulative
        else "Recovery of target dynamic effects",
        y=1.01,
    )
    figure.tight_layout()
    save_figure(
        figure,
        output_dir,
        "cumulative_effect_recovery" if cumulative else "dynamic_effect_recovery",
        dpi,
    )


def aggregate_dynamic_effects(dynamics: pd.DataFrame) -> pd.DataFrame:
    """Summarize pointwise recovery of dynamic and cumulative effects."""
    rows: list[dict[str, Any]] = []
    for keys, frame in dynamics.groupby(["source", "target", "horizon"], sort=False):
        source, target, horizon = keys
        effect_error = frame["effect_error"].to_numpy(dtype=float)
        cumulative_error = frame["cumulative_effect_error"].to_numpy(dtype=float)
        scaled_effect_error = frame["scaled_effect_error"].to_numpy(dtype=float)
        scaled_cumulative_error = frame["scaled_cumulative_effect_error"].to_numpy(
            dtype=float
        )
        rows.append(
            {
                "source": source,
                "target": target,
                "horizon": horizon,
                "true_effect": float(frame["true_effect"].iloc[0]),
                "estimated_effect_median": float(frame["estimated_effect"].median()),
                "estimated_effect_q05": float(frame["estimated_effect"].quantile(0.05)),
                "estimated_effect_q95": float(frame["estimated_effect"].quantile(0.95)),
                "effect_bias": float(np.mean(effect_error)),
                "effect_rmse": float(np.sqrt(np.mean(effect_error**2))),
                "true_cumulative_effect": float(
                    frame["true_cumulative_effect"].iloc[0]
                ),
                "estimated_cumulative_effect_median": float(
                    frame["estimated_cumulative_effect"].median()
                ),
                "estimated_cumulative_effect_q05": float(
                    frame["estimated_cumulative_effect"].quantile(0.05)
                ),
                "estimated_cumulative_effect_q95": float(
                    frame["estimated_cumulative_effect"].quantile(0.95)
                ),
                "cumulative_effect_bias": float(np.mean(cumulative_error)),
                "cumulative_effect_rmse": float(np.sqrt(np.mean(cumulative_error**2))),
                "true_scaled_effect": float(frame["true_scaled_effect"].iloc[0]),
                "estimated_scaled_effect_median": float(
                    frame["estimated_scaled_effect"].median()
                ),
                "estimated_scaled_effect_q05": float(
                    frame["estimated_scaled_effect"].quantile(0.05)
                ),
                "estimated_scaled_effect_q95": float(
                    frame["estimated_scaled_effect"].quantile(0.95)
                ),
                "scaled_effect_bias": float(np.mean(scaled_effect_error)),
                "scaled_effect_rmse": float(np.sqrt(np.mean(scaled_effect_error**2))),
                "true_scaled_cumulative_effect": float(
                    frame["true_scaled_cumulative_effect"].iloc[0]
                ),
                "estimated_scaled_cumulative_effect_median": float(
                    frame["estimated_scaled_cumulative_effect"].median()
                ),
                "estimated_scaled_cumulative_effect_q05": float(
                    frame["estimated_scaled_cumulative_effect"].quantile(0.05)
                ),
                "estimated_scaled_cumulative_effect_q95": float(
                    frame["estimated_scaled_cumulative_effect"].quantile(0.95)
                ),
                "scaled_cumulative_effect_bias": float(
                    np.mean(scaled_cumulative_error)
                ),
                "scaled_cumulative_effect_rmse": float(
                    np.sqrt(np.mean(scaled_cumulative_error**2))
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_baseline_recovery(baseline: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    """Plot residualization-baseline error by variable."""
    order = list(dict.fromkeys(baseline["residual_variable"].astype(str)))
    values = [
        baseline.loc[
            baseline["residual_variable"] == label,
            "baseline_rmse_in_residual_sd",
        ].dropna()
        for label in order
    ]
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    axis.boxplot(values, tick_labels=order, showfliers=False)
    axis.set_ylabel("Baseline RMSE / original residual SD")
    axis.set_title("Recovery of monthly seasonality and linear trend")
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    save_figure(figure, output_dir, "residualization_recovery", dpi)


def plot_real_vs_synthetic_diagnostics(
    summary: pd.DataFrame,
    labels: Sequence[str],
    output_dir: Path,
    dpi: int,
) -> None:
    """Plot real diagnostics against their synthetic simulation envelopes."""
    n_columns = 2
    n_acf_rows = max(1, math.ceil(len(labels) / n_columns))
    figure, axes = plt.subplots(
        n_acf_rows + 1,
        n_columns,
        figsize=(12.0, 2.8 * n_acf_rows + 4.8),
        squeeze=False,
    )
    acf_axes = axes[:n_acf_rows].ravel()
    acf = summary[summary["diagnostic_group"] == "autocorrelation"]
    for axis, label in zip(acf_axes, labels, strict=False):
        frame = acf[acf["variable"] == label].sort_values("lag")
        if frame.empty:
            axis.set_visible(False)
            continue
        lag = frame["lag"].to_numpy(dtype=int)
        q05 = frame["synthetic_q05"].to_numpy(dtype=float)
        q95 = frame["synthetic_q95"].to_numpy(dtype=float)
        median = frame["synthetic_median"].to_numpy(dtype=float)
        real = frame["real_value"].to_numpy(dtype=float)
        axis.fill_between(
            lag,
            q05,
            q95,
            color="#4C78A8",
            alpha=0.22,
            label="synthetic 5--95%",
        )
        axis.plot(lag, median, color="#4C78A8", linewidth=1.2, label="synthetic median")
        axis.plot(
            lag,
            real,
            color="black",
            marker="o",
            markersize=2.8,
            linewidth=1.3,
            label="real",
        )
        axis.axhline(0.0, color="0.65", linewidth=0.7)
        axis.set_title(str(label))
        axis.set_xticks(lag)
        axis.set_ylim(-1.0, 1.0)
        axis.set_xlabel("Lag (months)")
        axis.set_ylabel("Autocorrelation")
        axis.grid(alpha=0.15)
    for axis in acf_axes[len(labels) :]:
        axis.set_visible(False)
    if len(labels) and acf_axes[0].get_visible():
        acf_axes[0].legend(frameon=False, fontsize=8, ncol=2)

    marginal_axis = axes[-1, 0]
    marginal = summary[
        (summary["diagnostic_group"] == "marginal")
        & summary["diagnostic"].isin(MARGINAL_DIAGNOSTICS)
    ]
    marginal_matrix = np.full((len(labels), len(MARGINAL_DIAGNOSTICS)), np.nan)
    label_index = {str(label): index for index, label in enumerate(labels)}
    diagnostic_index = {
        diagnostic: index for index, diagnostic in enumerate(MARGINAL_DIAGNOSTICS)
    }
    for row in marginal.itertuples(index=False):
        if row.variable in label_index and row.diagnostic in diagnostic_index:
            marginal_matrix[
                label_index[row.variable], diagnostic_index[row.diagnostic]
            ] = float(row.synthetic_ecdf_at_real)
    marginal_image = marginal_axis.imshow(
        marginal_matrix,
        vmin=0.0,
        vmax=1.0,
        cmap="RdBu_r",
        aspect="auto",
    )
    short_names = ["SD", "IQR", "Skew", "Excess kurt.", "Q05", "Q95"]
    marginal_axis.set_xticks(
        np.arange(len(short_names)),
        labels=short_names,
        rotation=35,
        ha="right",
    )
    marginal_axis.set_yticks(np.arange(len(labels)), labels=list(labels))
    marginal_axis.set_title("Real marginal statistic within synthetic distribution")
    for row_index in range(len(labels)):
        for column_index in range(len(MARGINAL_DIAGNOSTICS)):
            value = marginal_matrix[row_index, column_index]
            if np.isfinite(value):
                marker = "*" if value < 0.05 or value > 0.95 else ""
                marginal_axis.text(
                    column_index,
                    row_index,
                    f"{value:.2f}{marker}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value < 0.20 or value > 0.80 else "black",
                )
    marginal_colorbar = figure.colorbar(
        marginal_image, ax=marginal_axis, fraction=0.046, pad=0.04
    )
    marginal_colorbar.set_label("Synthetic CDF at real value")
    marginal_axis.text(
        0.0,
        -0.28,
        "* outside the synthetic 5--95% envelope",
        transform=marginal_axis.transAxes,
        fontsize=8,
    )

    correlation_axis = axes[-1, 1]
    correlation = summary[summary["diagnostic_group"] == "contemporaneous_correlation"]
    correlation_matrix = np.full((len(labels), len(labels)), np.nan)
    np.fill_diagonal(correlation_matrix, 0.0)
    for row in correlation.itertuples(index=False):
        if row.variable not in label_index or row.paired_variable not in label_index:
            continue
        left = label_index[row.variable]
        right = label_index[row.paired_variable]
        difference = float(row.real_minus_synthetic_median)
        correlation_matrix[left, right] = difference
        correlation_matrix[right, left] = difference
    finite_correlation = np.abs(correlation_matrix[np.isfinite(correlation_matrix)])
    correlation_limit = (
        max(0.05, float(np.max(finite_correlation))) if len(finite_correlation) else 1.0
    )
    correlation_image = correlation_axis.imshow(
        correlation_matrix,
        vmin=-correlation_limit,
        vmax=correlation_limit,
        cmap="RdBu_r",
    )
    correlation_axis.set_xticks(
        np.arange(len(labels)), labels=list(labels), rotation=40, ha="right"
    )
    correlation_axis.set_yticks(np.arange(len(labels)), labels=list(labels))
    correlation_axis.set_title("Real minus median synthetic correlation")
    correlation_colorbar = figure.colorbar(
        correlation_image, ax=correlation_axis, fraction=0.046, pad=0.04
    )
    correlation_colorbar.set_label("Correlation difference")

    figure.suptitle(
        "Real-series diagnostics against synthetic simulation envelopes",
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    save_figure(figure, output_dir, "real_vs_synthetic_diagnostics", dpi)


def plot_real_vs_synthetic_series_example(
    real: pd.DataFrame,
    synthetic_example: pd.DataFrame,
    labels: Sequence[str],
    output_dir: Path,
    dpi: int,
) -> None:
    """Plot real residuals with the fixed first synthetic replicate."""
    figure, axes = plt.subplots(
        len(labels),
        1,
        figsize=(11.5, max(3.0, 1.9 * len(labels))),
        sharex=True,
        squeeze=False,
    )
    axes_array = axes.ravel()
    length = min(len(real), len(synthetic_example))
    x = np.arange(length)
    for axis, label in zip(axes_array, labels, strict=True):
        real_values = real[label].to_numpy(dtype=float)[:length]
        synthetic_column = f"{label}__recovered_residual"
        synthetic_values = synthetic_example[synthetic_column].to_numpy(dtype=float)[
            :length
        ]
        real_mean = float(np.mean(real_values))
        real_scale = float(np.std(real_values, ddof=1))
        if not np.isfinite(real_scale) or real_scale <= 0.0:
            real_scale = 1.0
        axis.plot(
            x,
            (real_values - real_mean) / real_scale,
            color="black",
            linewidth=1.0,
            label="real residual",
        )
        axis.plot(
            x,
            (synthetic_values - real_mean) / real_scale,
            color="#4C78A8",
            linewidth=0.9,
            alpha=0.8,
            label="fixed synthetic replicate",
        )
        axis.axhline(0.0, color="0.72", linewidth=0.6)
        axis.set_ylabel(str(label))
        axis.grid(alpha=0.12)
    tick_step = max(12, 12 * max(1, math.ceil(length / 120)))
    tick_positions = np.arange(0, length, tick_step)
    tick_labels = [
        f"{int(real.iloc[index]['year'])}-{int(real.iloc[index]['month']):02d}"
        for index in tick_positions
    ]
    axes_array[-1].set_xticks(
        tick_positions, labels=tick_labels, rotation=35, ha="right"
    )
    axes_array[-1].set_xlabel(
        "Calendar month (alignment is illustrative, not predictive)"
    )
    axes_array[0].legend(frameon=False, fontsize=8, ncol=2)
    figure.supylabel("Residual anomaly (real-series SD units)", x=0.01)
    figure.suptitle("Real series and the fixed first synthetic replicate", y=0.995)
    figure.tight_layout(rect=(0.02, 0.0, 1.0, 0.98))
    save_figure(figure, output_dir, "real_vs_synthetic_series_example", dpi)


def write_report(
    path: Path,
    *,
    source: SourceModel,
    statuses: pd.DataFrame,
    summary: pd.DataFrame,
    series_summary: pd.DataFrame,
    n_samples: int,
    noise_mode: str,
    edge_threshold: float,
) -> None:
    """Write a concise, self-contained interpretation guide."""
    successful = int((statuses["status"] == "fit").sum())
    failed = int((statuses["status"] != "fit").sum())
    overall = summary[summary["scope"] == "all"].set_index("metric")
    finite_series = series_summary[series_summary["synthetic_n"] > 0]
    series_coverage = (
        float(finite_series["real_inside_synthetic_90pct_envelope"].mean())
        if len(finite_series)
        else math.nan
    )

    def median(name: str) -> str:
        return (
            f"{float(overall.loc[name, 'median']):.3f}"
            if name in overall.index
            else "NA"
        )

    text = f"""# Single-pixel synthetic VAR--LiNGAM validation

Pixel: row `{source.row}`, column `{source.col}`\x20\x20
Synthetic record length: `{n_samples}` months\x20\x20
Successful fits: `{successful}`; failed fits: `{failed}`\x20\x20
Innovation generator: `{noise_mode}`\x20\x20
Edge threshold used for support recovery: `{edge_threshold:g}`

## What was tested

The stored pixel graph was treated as known truth.  Each replicate generated a
new structural VAR series, added the pixel's stored monthly seasonal pattern
and linear trend, re-estimated and removed that deterministic baseline, and
then refitted the same VAR--LiNGAM point model.  The comparison therefore tests
the complete residualization-plus-discovery workflow at the available record
length, rather than fitting directly to idealized residuals.

The main all-matrix median results were: coefficient correlation
`{median("coefficient_correlation")}`, standardized coefficient RMSE
`{median("standardized_coefficient_rmse")}`, standardized RMSE over known
nonzero edges `{median("true_edge_standardized_coefficient_rmse")}`, edge precision
`{median("precision")}`, edge recall `{median("recall")}`, edge F1
`{median("f1")}`, and sign agreement `{median("sign_agreement")}`.

Interpret coefficient recovery using both the scatter plot and the numerical
tables.  Precision measures how often recovered edges were truly present;
recall measures how many known edges were found.  Dynamic-effect recovery is a
separate and scientifically important check because different coefficient
errors can partly cancel or accumulate along causal paths.

## Real-versus-synthetic series adequacy

The observed residual series was compared with the distribution of the same
diagnostics across every successful synthetic replicate.  The diagnostics
cover marginal moments and quantiles, autocorrelation through lag 12,
contemporaneous and lagged cross-correlation, and lower-tail target events.
The real statistic fell inside the synthetic 5--95% envelope for
`{series_coverage:.1%}` of finite diagnostic comparisons.  This coverage is a
descriptive model-adequacy summary, not a calibrated global hypothesis test.
Because the default generator resamples empirical structural errors, marginal
innovation agreement is partly imposed by construction; state-series temporal
and multivariate diagnostics are more informative.

## Important limitation

This is an internal parameter-recovery experiment, not independent evidence
that the real-data graph is causally correct.  Its ground truth is the graph
previously estimated at this pixel.  The default independently resamples each
structural-error component, preserving its empirical marginal distribution
while enforcing the independence assumed by VAR--LiNGAM.  Run the joint-error
and Gaussian modes as sensitivity or negative-control experiments.

## Main files

- `coefficient_recovery.csv`: every known and recovered coefficient.
- `replicate_metrics.csv` and `summary_metrics.csv`: graph and coefficient metrics.
- `dynamic_effect_recovery.csv`: horizon-specific and cumulative target effects.
- `dynamic_effect_summary.csv`: median, 5--95% range, bias, and RMSE by horizon.
- `residualization_recovery.csv`: deterministic-model coefficient recovery.
- `residualization_baseline_recovery.csv`: baseline curve errors.
- `source_causal_coefficients.csv` and `source_residualization_parameters.csv`:
  the exact data-generating parameters.
- `source_innovation_moments.csv`: marginal skewness and excess kurtosis of the
  empirical structural-error pools.
- `real_timeseries.csv`: the observed residual record used for adequacy checks.
- `real_vs_synthetic_diagnostics.csv`: every real and replicate-level series
  diagnostic.
- `real_vs_synthetic_diagnostics_summary.csv`: real statistics and synthetic
  medians, 5--95% envelopes, coverage indicators, and simulation ranks.
- `replicate_status.csv`: failures are retained rather than silently dropped.
- `synthetic_series_example.csv`: the first complete synthetic replicate.
"""
    path.write_text(text, encoding="utf-8")


def validate_synthetic(
    config_path: str | Path,
    *,
    input_db: str | Path | None = None,
    input_table: str | None = None,
    residualization_model_table: str | None = None,
    graphs_db: str | Path,
    graphs_table: str = "pixel_graphs",
    row: int,
    col: int,
    target: str | None = None,
    n_samples: int = 240,
    replicates: int = 200,
    burnin: int = 200,
    noise_mode: str = "empirical-independent",
    seed: int = 0,
    workers: int = 1,
    var_lags: int | None = None,
    var_criterion: str | None = None,
    var_prune: bool | None = None,
    edge_threshold: float = 0.01,
    horizon: int = 12,
    low_quantile: float = 0.1,
    high_quantile: float = 0.9,
    min_fit_samples: int = 60,
    min_month_samples: int = 3,
    output_dir: str | Path,
    dpi: int = 300,
) -> Path:
    """Run a repeated, full-pipeline synthetic recovery experiment for one pixel.

    Parameters
    ----------
    row
        Reference-grid row of the source pixel.
    col
        Reference-grid column of the source pixel.
    target
        Residual target label; defaults to config reference_var.

    Returns
    -------
    Path
        Return the output directory or report path; write the configured scientific artifacts.
    """
    config_path = Path(config_path) if config_path is not None else None
    input_db = Path(input_db) if input_db is not None else None
    graphs_db = Path(graphs_db) if graphs_db is not None else None
    if n_samples is not None and (n_samples < 24):
        raise ValueError("Invalid n_samples: outside the supported range or choices")
    if replicates is not None and (replicates < 1):
        raise ValueError("Invalid replicates: outside the supported range or choices")
    if burnin is not None and (burnin < 0):
        raise ValueError("Invalid burnin: outside the supported range or choices")
    if noise_mode is not None and (
        noise_mode
        not in ["empirical-independent", "empirical-joint", "gaussian-independent"]
    ):
        raise ValueError("Invalid noise_mode: outside the supported range or choices")
    if workers is not None and (workers < 1):
        raise ValueError("Invalid workers: outside the supported range or choices")
    if var_lags is not None and (var_lags < 1):
        raise ValueError("Invalid var_lags: outside the supported range or choices")
    if var_criterion is not None and (
        var_criterion not in ["source", "none", "aic", "fpe", "hqic", "bic"]
    ):
        raise ValueError(
            "Invalid var_criterion: outside the supported range or choices"
        )
    if edge_threshold is not None and (edge_threshold < 0.0):
        raise ValueError(
            "Invalid edge_threshold: outside the supported range or choices"
        )
    if horizon is not None and (horizon < 0):
        raise ValueError("Invalid horizon: outside the supported range or choices")
    if low_quantile is not None and (low_quantile < 0.0 or low_quantile > 1.0):
        raise ValueError("Invalid low_quantile: outside the supported range or choices")
    if high_quantile is not None and (high_quantile < 0.0 or high_quantile > 1.0):
        raise ValueError(
            "Invalid high_quantile: outside the supported range or choices"
        )
    if min_fit_samples is not None and (min_fit_samples < 4):
        raise ValueError(
            "Invalid min_fit_samples: outside the supported range or choices"
        )
    if min_month_samples is not None and (min_month_samples < 1):
        raise ValueError(
            "Invalid min_month_samples: outside the supported range or choices"
        )
    output_dir = Path(output_dir) if output_dir is not None else None
    if dpi is not None and (dpi < 72):
        raise ValueError("Invalid dpi: outside the supported range or choices")
    if high_quantile <= low_quantile:
        raise ValueError("high-quantile must be greater than low-quantile.")
    if n_samples < min_fit_samples:
        raise ValueError(
            "n-samples must be at least min-fit-samples for residualization."
        )
    config = read_config(config_path)
    base_dir = config_path.parent
    graph_config = config.get("graph_discovery") or {}
    input_db = resolve_path(
        base_dir,
        input_db or graph_config.get("input_db") or config.get("timeseries_db"),
        base_dir / f"{config['name']}_ard.duckdb",
    )
    input_table = str(
        input_table
        or graph_config.get("input_table")
        or config.get("timeseries_table")
        or config["name"]
    )
    residualization_model_table = str(
        residualization_model_table or f"{input_table}_residualization_models"
    )
    require_files([input_db, graphs_db])
    graph = one_graph_row(graphs_db, graphs_table, row, col)
    source_lags = int(graph["var_lags"])
    n_lags = int(var_lags if var_lags is not None else source_lags)
    if n_lags != source_lags:
        raise ValueError(
            f"The fitted lag order must equal the source graph lag order for direct coefficient recovery ({source_lags})."
        )
    stored_criterion = graph.get("var_criterion")
    if isinstance(stored_criterion, float) and np.isnan(stored_criterion):
        stored_criterion = None
    if var_criterion in {None, "source"}:
        criterion = str(stored_criterion) if stored_criterion else None
    else:
        criterion = None if var_criterion == "none" else var_criterion
    prune = bool(graph.get("var_prune", True)) if var_prune is None else var_prune

    source = load_source_model(
        input_db=input_db,
        input_table=input_table,
        model_table=residualization_model_table,
        graph_db=graphs_db,
        graph_table=graphs_table,
        row=row,
        col=col,
        config=config,
        n_samples=n_samples,
    )
    target = target or str(config.get("reference_var", ""))
    if target not in source.labels:
        residualization = config.get("residualization") or {}
        suffix = str(residualization.get("suffix", "_resid"))
        if f"{target}{suffix}" in source.labels:
            target = f"{target}{suffix}"
        else:
            raise ValueError(
                f"Target {target!r} is not among graph variables {list(source.labels)}."
            )

    comparison_length = min(n_samples, len(source.original_residuals))
    real_values = source.original_residuals[:comparison_length]
    real_series = source.dates.iloc[:comparison_length].copy()
    for index, label in enumerate(source.labels):
        real_series[label] = real_values[:, index]
    target_index = list(source.labels).index(target)
    lower_tail_threshold = float(np.quantile(real_values[:, target_index], 0.10))
    real_series_diagnostics = series_diagnostic_records(
        real_values,
        source.labels,
        replicate=-1,
        series="real",
        target=target,
        lower_tail_threshold=lower_tail_threshold,
    )

    _, true_reduced_lagged = reduced_form_matrices(
        source.contemporaneous, source.lagged
    )
    true_radius = stability_radius(true_reduced_lagged)
    if not np.isfinite(true_radius) or true_radius >= 1.0:
        raise ValueError(
            f"The selected source graph is not dynamically stable (spectral radius={true_radius:.6g}); simulation would not be valid."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    seed_sequence = np.random.SeedSequence(seed)
    replicate_seeds = [
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in seed_sequence.spawn(replicates)
    ]
    report(
        f"Simulating {replicates} records of {n_samples} months for pixel "
        f"(row={row}, col={col}) with {workers} worker(s)..."
    )
    jobs = (
        delayed(run_replicate)(
            index,
            replicate_seeds[index],
            source,
            n_samples=n_samples,
            burnin=burnin,
            noise_mode=noise_mode,
            min_fit_samples=min_fit_samples,
            min_month_samples=min_month_samples,
            n_lags=n_lags,
            criterion=criterion,
            prune=prune,
            edge_threshold=edge_threshold,
            horizon=horizon,
            target=target,
            true_radius=true_radius,
            low_quantile=low_quantile,
            high_quantile=high_quantile,
        )
        for index in range(replicates)
    )
    results = Parallel(n_jobs=workers, verbose=5)(jobs)
    statuses = pd.DataFrame([result["status"] for result in results])
    coefficients = concatenate_results(results, "coefficients")
    metrics = concatenate_results(results, "metrics")
    residualization = concatenate_results(results, "residualization")
    baseline = concatenate_results(results, "baseline")
    dynamics = concatenate_results(results, "dynamics")
    synthetic_series_diagnostics = concatenate_results(results, "series_diagnostics")
    example_frames = [
        result["example"] for result in results if result.get("example") is not None
    ]
    if coefficients.empty:
        statuses.to_csv(output_dir / "replicate_status.csv", index=False)
        raise ValueError(
            "Every synthetic fit failed. See replicate_status.csv for errors."
        )
    summary = aggregate_metrics(metrics)
    dynamic_summary = aggregate_dynamic_effects(dynamics)
    series_diagnostic_summary = summarize_series_diagnostics(
        real_series_diagnostics,
        synthetic_series_diagnostics,
    )
    all_series_diagnostics = pd.concat(
        [real_series_diagnostics, synthetic_series_diagnostics],
        ignore_index=True,
    )

    statuses.to_csv(output_dir / "replicate_status.csv", index=False)
    coefficients.to_csv(output_dir / "coefficient_recovery.csv", index=False)
    metrics.to_csv(output_dir / "replicate_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    residualization.to_csv(output_dir / "residualization_recovery.csv", index=False)
    baseline.to_csv(output_dir / "residualization_baseline_recovery.csv", index=False)
    dynamics.to_csv(output_dir / "dynamic_effect_recovery.csv", index=False)
    dynamic_summary.to_csv(output_dir / "dynamic_effect_summary.csv", index=False)
    real_series.to_csv(output_dir / "real_timeseries.csv", index=False)
    all_series_diagnostics.to_csv(
        output_dir / "real_vs_synthetic_diagnostics.csv", index=False
    )
    series_diagnostic_summary.to_csv(
        output_dir / "real_vs_synthetic_diagnostics_summary.csv", index=False
    )
    source.residualization_models.to_csv(
        output_dir / "source_residualization_parameters.csv", index=False
    )
    reference_std = np.std(source.original_residuals, axis=0, ddof=1)
    source_coefficients = coefficient_records(
        -1,
        source.labels,
        source.contemporaneous,
        source.lagged,
        source.contemporaneous,
        source.lagged,
        reference_std,
        edge_threshold,
    )
    source_coefficients[
        [
            "lag",
            "matrix",
            "target",
            "source",
            "true_coefficient",
            "true_standardized_coefficient",
            "true_edge",
        ]
    ].to_csv(output_dir / "source_causal_coefficients.csv", index=False)
    pd.DataFrame(source.innovation_pool, columns=source.labels).to_csv(
        output_dir / "source_structural_innovations.csv", index=False
    )
    innovation_moments(source.innovation_pool, source.labels).to_csv(
        output_dir / "source_innovation_moments.csv", index=False
    )
    if example_frames:
        example_frames[0].to_csv(
            output_dir / "synthetic_series_example.csv", index=False
        )

    pool_centered = source.innovation_pool - np.mean(source.innovation_pool, axis=0)
    pool_correlation = np.corrcoef(pool_centered, rowvar=False)
    off_diagonal = pool_correlation[~np.eye(len(source.labels), dtype=bool)]
    parameters = {
        "config_path": str(config_path),
        "input_db": str(input_db),
        "input_table": input_table,
        "residualization_model_table": residualization_model_table,
        "graphs_db": str(graphs_db),
        "graphs_table": graphs_table,
        "row": row,
        "col": col,
        "labels": list(source.labels),
        "raw_variables": list(source.raw_variables),
        "target": target,
        "n_samples": n_samples,
        "real_series_comparison_samples": comparison_length,
        "replicates": replicates,
        "burnin": burnin,
        "noise_mode": noise_mode,
        "seed": seed,
        "var_lags": n_lags,
        "var_criterion": criterion,
        "var_prune": prune,
        "edge_threshold": edge_threshold,
        "horizon": horizon,
        "low_quantile": low_quantile,
        "high_quantile": high_quantile,
        "seasonal_model": source.seasonal_model,
        "include_trend": source.include_trend,
        "fit_end_year": source.fit_end_year,
        "true_stability_radius": true_radius,
        "innovation_pool_size": len(source.innovation_pool),
        "source_innovation_max_abs_correlation": float(np.nanmax(np.abs(off_diagonal))),
        "successful_replicates": int((statuses["status"] == "fit").sum()),
        "failed_replicates": int((statuses["status"] == "failed").sum()),
        "contemporaneous_matrix": source.contemporaneous.tolist(),
        "lagged_matrices": source.lagged.tolist(),
    }
    (output_dir / "simulation_parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )

    plot_coefficient_recovery(coefficients, output_dir, dpi)
    plot_recovery_metrics(metrics, output_dir, dpi)
    plot_dynamic_recovery(dynamics, output_dir, dpi)
    plot_dynamic_recovery(dynamics, output_dir, dpi, cumulative=True)
    plot_baseline_recovery(baseline, output_dir, dpi)
    plot_real_vs_synthetic_diagnostics(
        series_diagnostic_summary,
        source.labels,
        output_dir,
        dpi,
    )
    if example_frames:
        plot_real_vs_synthetic_series_example(
            real_series,
            example_frames[0],
            source.labels,
            output_dir,
            dpi,
        )
    write_report(
        output_dir / "validation_report.md",
        source=source,
        statuses=statuses,
        summary=summary,
        series_summary=series_diagnostic_summary,
        n_samples=n_samples,
        noise_mode=noise_mode,
        edge_threshold=edge_threshold,
    )

    overall = summary[summary["scope"] == "all"].set_index("metric")
    report("")
    report("Synthetic validation complete.")
    report(f"Successful replicates: {(statuses['status'] == 'fit').sum()}/{replicates}")
    for metric_name in [
        "coefficient_correlation",
        "standardized_coefficient_rmse",
        "precision",
        "recall",
        "f1",
        "sign_agreement",
    ]:
        if metric_name in overall.index:
            report(
                f"Median {metric_name}: {float(overall.loc[metric_name, 'median']):.3f}"
            )
    report(f"Output directory: {output_dir}")
    report(f"Report: {output_dir / 'validation_report.md'}")
    return output_dir
