"""Export a remote DuckDB table over SSH and load it into local pandas.

Requires DuckDB in both Python environments. SSH authentication uses the normal
OpenSSH configuration (including an already authenticated ControlMaster).
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import duckdb

REMOTE_ROOT = "/dss/dsstbyfs02/pn49cu/pn49cu-dss-0016/drought-causality"
DEFAULT_DATABASE = REMOTE_ROOT + "/dive_db.duckdb"

# Runs in the remote Python environment, with no Confoundry installation needed.
# A temporary Parquet export gives a consistent read-only database snapshot and
# avoids transferring unrelated tables or relying on matching pandas versions.
REMOTE_SCRIPT = r'''
import json, shutil, sys, tempfile
from pathlib import Path
import duckdb

options = json.loads(sys.argv[1])
def quote(name):
    return '"' + name.replace('"', '""') + '"'

with duckdb.connect(options['database'], read_only=True) as con:
    con.execute("SET threads = 2")
    tables = con.execute("""
        SELECT table_schema, table_name FROM information_schema.tables
        WHERE table_catalog = current_database()
        ORDER BY table_schema, table_name
    """).fetchall()
    if options['inspect']:
        result = []
        for schema, table in tables:
            qualified = quote(schema) + '.' + quote(table)
            columns = con.execute('DESCRIBE SELECT * FROM ' + qualified).fetchall()
            result.append({'schema': schema, 'table': table,
                           'columns': [{'name': c[0], 'type': c[1]} for c in columns]})
        print(json.dumps(result, indent=2))
    else:
        table = options['table']
        schema = options['schema']
        if table is None:
            candidates = [(s, t) for s, t in tables
                          if t not in ('geotiff_catalog', 'locations')]
            if len(candidates) != 1:
                raise ValueError('Specify a measurement table using --table; '
                                 'run --inspect first. Available: ' + repr(tables))
            schema, table = candidates[0]
        if (schema, table) not in tables:
            raise ValueError('Table not found: ' + repr((schema, table)))
        query = 'SELECT * FROM ' + quote(schema) + '.' + quote(table)
        if options['limit'] is not None:
            query += ' LIMIT ' + str(int(options['limit']))
        with tempfile.TemporaryDirectory(prefix='confoundry-export-') as tmp:
            path = Path(tmp) / 'data.parquet'
            con.execute("COPY (" + query + ") TO '" + str(path).replace("'", "''")
                        + "' (FORMAT PARQUET, COMPRESSION ZSTD)")
            with path.open('rb') as source:
                shutil.copyfileobj(source, sys.stdout.buffer)
'''


def _command(host, remote_python, database, table=None, schema="main",
             limit=None, inspect=False):
    if host.startswith("-"):
        raise ValueError("SSH host must not begin with '-'")
    if limit is not None and (not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a nonnegative integer")
    options = dict(database=str(database), table=table, schema=schema,
                   limit=limit, inspect=inspect)
    remote = shlex.join([remote_python, "-c", REMOTE_SCRIPT, json.dumps(options)])
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            host, remote]


def inspect_remote_database(host="terrabyte", database=DEFAULT_DATABASE,
                            remote_python="python3"):
    """Return remote table names and column types without loading table data."""
    result = subprocess.run(
        _command(host, remote_python, database, inspect=True),
        check=True, stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def read_local_dataframe(path):
    """Read an exported Parquet file into pandas without requiring PyArrow."""
    with duckdb.connect() as con:
        return con.read_parquet(str(path)).fetchdf()


def fetch_dataframe(output, host="terrabyte", database=DEFAULT_DATABASE,
                    table=None, schema="main", remote_python="python3", limit=None):
    """Save a remote table as local Parquet and return a pandas DataFrame.

    Omitting table selects the sole non-catalogue table, otherwise selection is
    explicit. No raster files are read by this function. With limit=None all
    rows are fetched; the resulting DataFrame must fit in local memory.
    An existing output is replaced only after transfer and validation succeed.
    """
    command = _command(host, remote_python, database, table, schema, limit)
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=output.name + ".", suffix=".part",
                                     dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as target:
            subprocess.run(command, stdout=target, check=True)
        df = read_local_dataframe(temporary)
        os.replace(temporary, output)
        return df
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="terrabyte")
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument("--remote-python", default="python3")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--table")
    parser.add_argument("--schema", default="main")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default="data/norwegian_ocean/norwegian_ocean.parquet")
    args = parser.parse_args(argv)
    if args.inspect:
        print(json.dumps(inspect_remote_database(args.host, args.database,
                                                args.remote_python), indent=2))
    else:
        df = fetch_dataframe(args.output, args.host, args.database, args.table,
                             args.schema, args.remote_python, args.limit)
        print(f"Saved {len(df):,} rows × {len(df.columns)} columns to {args.output}")
        print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
