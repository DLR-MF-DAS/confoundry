"""CLI defaults, relative to the working directory rather than site-packages."""

from pathlib import Path

ROOT = Path(".")
DATA_DIRECTORY = Path("data/norwegian_ocean")
DEFAULT_DATABASE = DATA_DIRECTORY / "norwegian_ocean_monthly_simplified.duckdb"
DEFAULT_CATALOG = DATA_DIRECTORY / "dive_db.duckdb"
DEFAULT_MAP = DATA_DIRECTORY / "norwegian_ocean_map.html"
TARGET = "plankton_abundance"
