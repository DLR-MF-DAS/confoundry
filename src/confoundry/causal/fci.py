import duckdb
import pandas as pd
import numpy as np
import os
from pathlib import Path
from itertools import repeat
from tqdm.contrib.concurrent import process_map
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.utils.cit import kci


def bootstrap_once(seed, df, columns, samples):
    analysis_df = df.sample(n=samples, replace=True, random_state=seed)[list(columns)]
    labels = analysis_df.columns.tolist()
    cg, edges = fci(
        analysis_df.values,
        depth=-1,
        alpha=0.01,
        independence_test_method=kci,
        labels=labels,
    )
    return {"labels": labels, "graph": list(cg.graph)}


def discover_fci(
    *,
    input_db: str | None = None,
    input_table: str | None = None,
    columns: tuple[str, ...] = (),
    output: str | None = None,
    samples: int = 2000,
    bootstrap_samples: int = 2000,
    processes: int = 1,
) -> pd.DataFrame:
    """Run discover fci.

    Parameters
    ----------
    input_db
        A DuckDB database with the input table
    input_table
        Input table name
    columns
        Column names to be used
    output
        Output file name for the DuckDB file
    samples
        How many rows to sample with replacement
    bootstrap_samples
        How many samples for bootstrapping
    processes
        Number of processes

    Returns
    -------
    pd.DataFrame
        Return the computed result table. The configured database, CSV, and figure outputs are also written.
    """
    conn = duckdb.connect(input_db)
    tables = list(conn.sql("SHOW TABLES").df()["name"])
    if input_table not in tables:
        raise ValueError(
            f"The table {input_table} not in the {input_db} database. The available tables are: {tables}"
        )
    colnames = ["year", "month", "row", "col", "x", "y"] + [
        c.split(",")[0] for c in columns
    ]
    colnames_str = ",".join(colnames)
    df = conn.execute(f"SELECT {colnames_str} FROM {input_table}").fetchdf()

    if "year" not in df.columns or "month" not in df.columns:
        raise ValueError("Input table must contain 'year' and 'month' columns.")

    # Use row/col as spatial identity if present; otherwise fall back to x/y.
    if {"row", "col"}.issubset(df.columns):
        group_keys = ["row", "col"]
    elif {"x", "y"}.issubset(df.columns):
        group_keys = ["x", "y"]
    else:
        raise ValueError(
            "Input table must contain either ('row','col') or ('x','y') so shifts can be applied within each spatial location."
        )

    # Create a proper monthly timestamp for alignment
    df = df.copy()
    df["_month_index"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))

    columns_ = []

    for spec in columns:
        parts = [p.strip() for p in spec.split(",")]

        if len(parts) == 1:
            col = parts[0]
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in table.")
            columns_.append(col)

        elif len(parts) == 2:
            col = parts[0]
            month_shift = int(parts[1])

            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in table.")

            # Build a shifted lookup table for this variable
            shifted = df[group_keys + ["_month_index", col]].copy()
            shifted["_month_index"] = shifted["_month_index"] - pd.DateOffset(
                months=month_shift
            )

            shifted_name = col
            shifted = shifted.rename(columns={col: shifted_name})

            # Merge shifted values back onto the original rows
            df = df.drop(columns=[shifted_name], errors="ignore").merge(
                shifted,
                on=group_keys + ["_month_index"],
                how="left",
            )

            columns_.append(shifted_name)

        else:
            raise ValueError(
                f"Invalid column specification '{spec}'. Use either 'column' or 'column,shift_months'."
            )

    columns = columns_
    df = df.dropna(subset=columns)
    df = df.drop(columns=["_month_index"])

    conn.close()
    if len(columns) < 1:
        raise ValueError(
            f"Please specify one or more columns from {df.columns.tolist()}"
        )
    result = process_map(
        bootstrap_once,
        range(bootstrap_samples),
        repeat(df),
        repeat(columns),
        repeat(samples),
        max_workers=processes,
        chunksize=1,
    )
    result_df = pd.DataFrame(result)
    conn = duckdb.connect(output)
    conn.sql("CREATE OR REPLACE TABLE graphs AS SELECT * FROM result_df")
    conn.close()
    return result_df
