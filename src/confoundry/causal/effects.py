import duckdb
import rasterio
import os
from rasterio.transform import xy, rowcol, from_origin
from rasterio.warp import transform as crs_transform
import pandas as pd
import numpy as np
from pathlib import Path
from dowhy import CausalModel
import glob
from tqdm.contrib.concurrent import process_map
import warnings


def process_group(task):
    row_col, group, params = task
    group = group.dropna()
    row, col = row_col
    if len(group) < 10:
        return row, col, params["fill_value"]
    model = params["model_cls"](
        data=group,
        treatment=params["treatment"],
        outcome=params["outcome"],
        graph=params["graph"],
    )
    estimand = model.identify_effect()
    estimate = model.estimate_effect(
        estimand,
        method_name=params["method_name"],
        control_value=params["control_value"],
        treatment_value=params["treatment_value"],
    )
    uq = False
    if uq:
        ref = model.refute_estimate(
            estimand,
            estimate,
            method_name="bootstrap_refuter",
            num_simulations=500,
        )
    value = float(getattr(estimate, "value", estimate))
    return row, col, value


def timeseries_causal_analysis(
    df,
    graph,
    treatment,
    outcome,
    method_name="backdoor.linear_regression",
    control_value=-1,
    treatment_value=1,
    fill_value=np.nan,
    model_cls=None,
    max_workers=1,
):
    """
    Estimate a causal effect per (row, col) cell for a gridded outcome.

    IMPORTANT INVARIANT
    -------------------
    The returned array has the SAME spatial shape as the outcome grid.
    Each (row, col) pair is interpreted as a direct array index.
    No remapping, compaction, or resizing is performed.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain:
          - integer 'row' and 'col' grid indices
          - treatment and outcome columns
        Missing grid cells are allowed and will be filled with `fill_value`.
    graph : str
        DoWhy causal graph specification.
    treatment : str
        Name of the treatment column.
    outcome : str
        Name of the outcome column.
    method_name : str
        DoWhy estimator method.
    fill_value : float
        Value for cells with insufficient data or failed estimation.
    model_cls : class, optional
        DoWhy-compatible CausalModel class (for testing or injection).

    Returns
    -------
    numpy.ndarray
        2D array of causal effect estimates with shape:
        (max_row + 1, max_col + 1)
    """
    if model_cls is None:
        if CausalModel is None:
            raise ImportError("dowhy is not available; install dowhy or pass model_cls")
        model_cls = CausalModel
    for colname in ("row", "col", treatment, outcome):
        if colname not in df.columns:
            raise KeyError("df is missing required column: " + colname)
    if not np.issubdtype(df["row"].dtype, np.integer):
        raise ValueError("'row' must be integer grid indices")
    if not np.issubdtype(df["col"].dtype, np.integer):
        raise ValueError("'col' must be integer grid indices")
    max_row = int(df["row"].max())
    max_col = int(df["col"].max())
    if max_row < 0 or max_col < 0:
        raise ValueError("row/col indices must be non-negative")
    result = np.full((max_row + 1, max_col + 1), fill_value)
    warnings.filterwarnings("ignore")

    def append_args(gen):
        for item in gen:
            yield item + (
                {
                    "fill_value": fill_value,
                    "model_cls": model_cls,
                    "treatment": treatment,
                    "outcome": outcome,
                    "graph": graph,
                    "method_name": method_name,
                    "control_value": control_value,
                    "treatment_value": treatment_value,
                },
            )

    groups = list(append_args(df.groupby(["row", "col"], sort=False)))
    for row, col, value in process_map(
        process_group, groups, max_workers=max_workers, ascii=True
    ):
        result[row][col] = value
    warnings.resetwarnings()
    return result


from confoundry.data.rasters import save_geotiff as save_array_as_geotiff


def estimate_database_effects(
    *,
    input_db: str | None = None,
    input_table: str | None = None,
    graph_file: str | None = None,
    treatment: str | None = None,
    outcome: str | None = None,
    output_file: str | None = None,
    reference: str | None = None,
    max_workers: int = 1,
    control_value: int = 0,
    treatment_value: int = 1,
) -> np.ndarray:
    """Run estimate database effects.

    Parameters
    ----------
    input_db
        A DuckDB database with the input table
    input_table
        Input table name
    graph_file
        A causal graph file in graphviz format
    treatment
        Name of the treatment column
    outcome
        Name of the outcome column
    output_file
        Name of the output file
    reference
        Reference GeoTIFF when saving the result
    max_workers
        Number of parallel processes
    control_value
        Value of the control for estimate effect
    treatment_value
        Value of the treatment for estimate effect

    Returns
    -------
    np.ndarray
        Return the effect raster; also write the configured GeoTIFF.
    """
    conn = duckdb.connect(input_db)
    tables = list(conn.sql("SHOW TABLES").df()["name"])
    if input_table not in tables:
        raise ValueError(
            f"The table {input_table} not in the {input_db} database. The tables available tables are: {tables}"
        )
    df = conn.execute(f"SELECT * FROM {input_table}").fetchdf()
    with open(graph_file, "rt") as fd:
        graph = fd.read()
    result = timeseries_causal_analysis(
        df,
        graph,
        treatment,
        outcome,
        max_workers=max_workers,
        control_value=control_value,
        treatment_value=treatment_value,
    )
    save_array_as_geotiff(result, reference, output_file)
    return result
