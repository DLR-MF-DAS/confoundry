"""Data access and raster ingestion.

Catalogue rows describe source files; measurement rows contain pixel values.
Use `load_table` for general DuckDB tables and `confoundry.ocean.load_dataframe`
for the positive-abundance ocean dataset. Reads always open databases read-only.

```python
from confoundry import data
df = data.load_table("measurements.duckdb", "norwegian_ocean")
```
"""

from pathlib import Path
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .remote_dataframe import fetch_dataframe, inspect_remote_database

__all__ = [
    "load_table",
    "download",
    "gather_catalog",
    "fetch_dataframe",
    "inspect_remote_database",
]


def load_table(
    database: str | Path, table: str, *, columns: Sequence[str] | None = None
):
    """Return a pandas DataFrame from a read-only DuckDB connection.

    Names are quoted as SQL identifiers, including spaces and embedded quotes.
    An empty column list is rejected. This generic reader does not filter rows.
    """
    import duckdb

    def quote(name):
        return '"' + name.replace('"', '""') + '"'

    if columns is not None and not columns:
        raise ValueError("columns must be None or a nonempty sequence")
    selection = "*" if columns is None else ", ".join(quote(c) for c in columns)
    with duckdb.connect(str(database), read_only=True) as con:
        return con.execute(f"SELECT {selection} FROM {quote(table)}").fetchdf()


def download(config_path: str | Path = "config.yaml"):
    """Download configured sources and return FetchEO reports.

    Requires source credentials where applicable. The YAML determines region,
    dates, enabled downloaders, destination files and catalogue database.
    """
    from .download_to_db import download_from_config

    return download_from_config(str(config_path))


def gather_catalog(
    database: str | Path,
    output: str | Path,
    raster_base: str | Path,
    location: str,
    reference_var: str,
    temporal_resolution: str,
    *,
    start_date=None,
    end_date=None,
    variables=None,
    reducers=None,
    max_workers: int = 1,
):
    """Sample successful catalogue rasters onto a common grid and write DuckDB.

    ``temporal_resolution`` is ``daily`` or ``monthly``. Monthly means equally
    weight valid daily means. ``reducers`` maps variables to ``mean`` or
    ``bitwise_or``. Dates are inclusive; existing output files are protected.
    Returns the gathering/validation summary. Missing successful files are errors.
    """
    from .gather_catalog import gather_catalog_to_database

    return gather_catalog_to_database(
        database,
        output,
        raster_base,
        location,
        reference_var,
        temporal_resolution,
        start_date=start_date,
        end_date=end_date,
        variables=variables,
        reducers=reducers,
        max_workers=max_workers,
    )


def __getattr__(name):
    if name in ("fetch_dataframe", "inspect_remote_database"):
        from . import remote_dataframe

        return getattr(remote_dataframe, name)
    raise AttributeError(name)
