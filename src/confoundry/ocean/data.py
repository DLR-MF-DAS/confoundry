"""Read-only pandas access to gathered measurements and source metadata."""

import duckdb
from confoundry.ocean.defaults import DEFAULT_DATABASE, DEFAULT_CATALOG


def load_dataframe(
    database=DEFAULT_DATABASE, start_date=None, end_date=None, variables=None
):
    """Return positive-abundance monthly measurements as a pandas DataFrame.

    ``start_date`` and ``end_date`` are inclusive. ``variables`` optionally selects
    measurement columns while retaining time/year/month, row/col and x/y. Zero or
    nonfinite total abundance is excluded even when that column is not selected.
    The database is read-only; the returned frame is independent of its connection.
    """
    with duckdb.connect(str(database), read_only=True) as con:
        columns = "*"
        if variables:
            names = list(
                dict.fromkeys(
                    ["time", "year", "month", "row", "col", "x", "y"] + list(variables)
                )
            )
            columns = ", ".join('"' + name.replace('"', '""') + '"' for name in names)
        available = {
            row[0] for row in con.execute("DESCRIBE norwegian_ocean").fetchall()
        }
        conditions, parameters = [], []
        if "plankton_abundance" in available:
            conditions.append("isfinite(plankton_abundance) AND plankton_abundance > 0")
        if start_date:
            conditions.append("time >= CAST(? AS TIMESTAMP)")
            parameters.append(start_date)
        if end_date:
            conditions.append("time < CAST(? AS DATE) + INTERVAL 1 DAY")
            parameters.append(end_date)
        query = f"SELECT {columns} FROM norwegian_ocean"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        return con.execute(query, parameters).fetchdf()


def load_catalog(database=DEFAULT_CATALOG, location="norwegian_ocean"):
    """Return all Norwegian Ocean catalogue records, including failed downloads."""
    with duckdb.connect(str(database), read_only=True) as con:
        return con.execute(
            "SELECT * FROM geotiff_catalog WHERE location_nickname = ? "
            "ORDER BY acquisition_time, data_source, variable_name, catalog_id",
            [location],
        ).fetchdf()
