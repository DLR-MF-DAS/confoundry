"""Load the locally downloaded Norwegian Ocean catalogue into pandas.

Run ``.venv/bin/python -i scripts/load_norwegian_ocean.py`` to leave ``df``
available in an interactive Python session. These are file metadata, not raster
pixel values. The database is always opened read-only.
"""

import argparse
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = ROOT / "data/norwegian_ocean/dive_db.duckdb"


def load_dataframe(database=DEFAULT_DATABASE):
    """Return all Norwegian Ocean catalogue records, including failed downloads."""
    with duckdb.connect(str(database), read_only=True) as con:
        return con.execute(
            "SELECT * FROM geotiff_catalog WHERE location_nickname = ? "
            "ORDER BY acquisition_time, data_source, variable_name, catalog_id",
            ["norwegian_ocean"],
        ).fetchdf()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/norwegian_ocean/catalogue.parquet")
    args = parser.parse_args()
    frame = load_dataframe(args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.register("catalogue", frame)
        con.execute("COPY catalogue TO '" + str(args.output).replace("'", "''")
                    + "' (FORMAT PARQUET, COMPRESSION ZSTD)")
        recovered = con.read_parquet(str(args.output)).fetchdf()
    import pandas as pd
    pd.testing.assert_frame_equal(frame, recovered)
    print(f"df: {len(frame):,} records, {len(frame.columns)} columns")
    print(f"Saved and verified: {args.output}")
    print(frame.groupby(["data_source", "download_status"]).size().to_string())
    return frame


if __name__ == "__main__":
    df = main()
