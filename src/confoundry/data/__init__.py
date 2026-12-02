"""Data access and raster ingestion.

Catalogue rows describe source files; measurement rows contain pixel values.
Use `load_table` for general DuckDB tables and `confoundry.ocean.load_dataframe`
for the positive-abundance ocean dataset. Reads always open databases read-only.

```python
from confoundry import data
df = data.load_table("measurements.duckdb", "norwegian_ocean")
```
"""

from confoundry._lazy import resolve
from typing import TYPE_CHECKING


from pathlib import Path
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from confoundry.data.remote import fetch_dataframe, inspect_remote_database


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
    from confoundry.data.downloads import download_from_config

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
    observation_columns=None,
    max_workers: int = 1,
):
    """Sample successful catalogue rasters onto a common grid and write DuckDB.

    ``temporal_resolution`` is ``daily`` or ``monthly``. Monthly means equally
    weight valid daily means. ``reducers`` maps variables to ``mean`` or
    ``bitwise_or``. Dates are inclusive; existing output files are protected.
    Returns the gathering/validation summary. Missing successful files are errors.
    ``observation_columns`` restricts daily output to pixels with finite
    components and a finite positive sum, matching other variables by date.
    """
    from confoundry.data.catalog import gather_catalog_to_database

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
        observation_columns=observation_columns,
        max_workers=max_workers,
    )


def sample_rasters(files, reference: str, *, year: int, month: int):
    """Return one month's raster values as a pandas DataFrame.

    ``files`` maps variable names to raster paths; ``reference`` selects the
    original grid. Nodata becomes NaN and raster scale/offset metadata is applied.
    The frame includes original row/column indices, coordinates and seasonal
    sine/cosine. Source rasters are closed before returning.
    """
    from confoundry.data.ingestion import assemble_data_frame

    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")
    if reference not in files:
        raise ValueError(f"Reference variable {reference!r} is absent from files")
    return assemble_data_frame((year, month, reference, files))


_EXPORTS = {
    "gather_from_config": ("data.ingestion", "gather_from_config"),
    "assemble_timeseries": ("data.ingestion", "assemble_timeseries"),
    "export_window": ("data.samples", "export_window"),
    "fetch_dataframe": ("data.remote", "fetch_dataframe"),
    "inspect_remote_database": ("data.remote", "inspect_remote_database"),
    "save_geotiff": ("data.rasters", "save_geotiff"),
}
__all__ = [
    "load_table",
    "download",
    "gather_catalog",
    "fetch_dataframe",
    "inspect_remote_database",
    "gather_from_config",
    "assemble_timeseries",
    "sample_rasters",
    "export_window",
    "save_geotiff",
]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.data.ingestion import gather_from_config as gather_from_config
    from confoundry.data.ingestion import assemble_timeseries as assemble_timeseries
    from confoundry.data.samples import export_window as export_window
    from confoundry.data.remote import fetch_dataframe as fetch_dataframe
    from confoundry.data.remote import (
        inspect_remote_database as inspect_remote_database,
    )
    from confoundry.data.rasters import save_geotiff
