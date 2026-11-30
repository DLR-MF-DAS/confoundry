"""Load gathered raster measurements (not the file catalogue) into pandas.

From the repository root:
    .venv/bin/python -i scripts/load_norwegian_ocean_measurements.py

The interactive variable ``df`` contains one row per pixel/month with plankton
coverage, shallow CMEMS depth means, and summed plankton abundance.
Use --start-date, --end-date and repeated --variable to load a smaller subset.
"""

import argparse
from pathlib import Path

import duckdb


DEFAULT_DATABASE = (Path(__file__).resolve().parents[1]
                    / 'data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb')


def load_dataframe(database=DEFAULT_DATABASE, start_date=None, end_date=None, variables=None):
    with duckdb.connect(str(database), read_only=True) as con:
        columns = '*'
        if variables:
            names = list(dict.fromkeys(['time', 'year', 'month', 'row', 'col', 'x', 'y']
                                       + list(variables)))
            columns = ', '.join('"' + name.replace('"', '""') + '"' for name in names)
        conditions, parameters = [], []
        if start_date:
            conditions.append('time >= CAST(? AS TIMESTAMP)')
            parameters.append(start_date)
        if end_date:
            conditions.append('time < CAST(? AS DATE) + INTERVAL 1 DAY')
            parameters.append(end_date)
        query = f'SELECT {columns} FROM norwegian_ocean'
        if conditions:
            query += ' WHERE ' + ' AND '.join(conditions)
        return con.execute(query, parameters).fetchdf()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--start-date')
    parser.add_argument('--end-date')
    parser.add_argument('--variable', action='append')
    args = parser.parse_args()
    frame = load_dataframe(args.database, args.start_date, args.end_date, args.variable)
    print(f'df: {len(frame):,} rows × {len(frame.columns)} columns')
    print(f'Memory: {frame.memory_usage(deep=True).sum() / 1e9:.2f} GB')
    print(frame.head())
    return frame


if __name__ == '__main__':
    df = main()
