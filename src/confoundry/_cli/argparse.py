"""Argument definitions and thin adapters; scientific code lives in domain packages."""

from confoundry.ocean.simplification import simplify_database

from pathlib import Path
import click
from confoundry._cli import invoke
import argparse
import json


from confoundry.data.remote import (
    DEFAULT_DATABASE,
    inspect_remote_database,
    fetch_dataframe,
)


def remote_dataframe(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="terrabyte")
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument("--remote-python", default="python3")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--table")
    parser.add_argument("--schema", default="main")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output", default="data/norwegian_ocean/norwegian_ocean.parquet"
    )
    args = parser.parse_args(argv)
    if args.inspect:
        print(
            json.dumps(
                inspect_remote_database(args.host, args.database, args.remote_python),
                indent=2,
            )
        )
    else:
        df = fetch_dataframe(
            args.output,
            args.host,
            args.database,
            args.table,
            args.schema,
            args.remote_python,
            args.limit,
        )
        print(f"Saved {len(df):,} rows × {len(df.columns)} columns to {args.output}")
        print(df.head().to_string(index=False))


def simplify_ocean(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-db", required=True)
    parser.add_argument("--output-db", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(simplify_database(args.input_db, args.output_db), indent=2))
