"""Load gathered raster measurements (not the file catalogue) into pandas.

From the repository root:
    .venv/bin/python -i scripts/load_norwegian_ocean_measurements.py

The interactive variable ``df`` contains one row per pixel/month with plankton
coverage, shallow CMEMS depth means, and summed plankton abundance. Zero total
abundance is missing: those rows are always excluded from the simplified data.
Use --start-date, --end-date and repeated --variable to load a smaller subset.
Add --map to save and open an interactive map (background tiles need internet).
Use --map-month YYYY-MM for a single month; otherwise map values are pixel means
over the loaded date range. Maps show only rows with observed positive abundance.
"""

import argparse
from pathlib import Path

import duckdb


DEFAULT_DATABASE = (Path(__file__).resolve().parents[1]
                    / 'data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb')
DEFAULT_MAP = DEFAULT_DATABASE.parent / 'norwegian_ocean_map.html'


def load_dataframe(database=DEFAULT_DATABASE, start_date=None, end_date=None, variables=None):
    with duckdb.connect(str(database), read_only=True) as con:
        columns = '*'
        if variables:
            names = list(dict.fromkeys(['time', 'year', 'month', 'row', 'col', 'x', 'y']
                                       + list(variables)))
            columns = ', '.join('"' + name.replace('"', '""') + '"' for name in names)
        available = {row[0] for row in con.execute('DESCRIBE norwegian_ocean').fetchall()}
        conditions, parameters = [], []
        if 'plankton_abundance' in available:
            conditions.append('isfinite(plankton_abundance) AND plankton_abundance > 0')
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


def map_points(frame, variable='plankton_abundance', month=None, positive_only=False):
    """Collapse repeated monthly locations to one point per grid pixel."""
    import pandas as pd

    required = {'time', 'row', 'col', 'x', 'y', variable, 'plankton_abundance'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing map columns: {sorted(missing)}')
    selected = frame[frame.plankton_abundance.notna() & (frame.plankton_abundance > 0)]
    if month:
        selected = selected[selected.time.dt.to_period('M') == pd.Period(month, freq='M')]
    if selected.empty:
        raise ValueError('No measurements match the selected map dates')
    points = selected.groupby(['row', 'col'], as_index=False).agg(
        x=('x', 'first'), y=('y', 'first'), value=(variable, 'mean'),
        months=('time', 'nunique'), plankton_max=('plankton_abundance', 'max'),
    )
    if positive_only:
        points = points[points.plankton_max > 0].copy()
    if points.empty:
        raise ValueError('No pixels have positive plankton abundance in these dates')
    period = (selected.time.min().strftime('%Y-%m') + ' to '
              + selected.time.max().strftime('%Y-%m'))
    return points, period


def create_map(frame, variable='plankton_abundance', month=None, positive_only=False):
    """Return a Plotly map; no Graphviz or additional packages are required."""
    from html import escape
    import plotly.graph_objects as go

    points, period = map_points(frame, variable, month, positive_only)
    background = points.value.isna()
    if variable == 'plankton_abundance':
        background |= points.value <= 0
    fig = go.Figure()
    for mask, name, colored in [(background, 'Zero / missing' if variable == 'plankton_abundance'
                                 else 'Missing value', False),
                                (~background, 'Measured value', True)]:
        subset = points[mask]
        if subset.empty:
            continue
        marker = dict(size=4, color='#72828e', opacity=0.5)
        if colored:
            marker = dict(size=8, color=subset.value.to_numpy(), colorscale='Viridis',
                          opacity=0.9, showscale=True,
                          colorbar=dict(title='Mean value', thickness=14))
        fig.add_trace(go.Scattermap(
            lat=subset.y.to_numpy(), lon=subset.x.to_numpy(), mode='markers', name=name,
            marker=marker,
            customdata=subset[['row', 'col', 'months', 'value', 'plankton_max']].to_numpy().tolist(),
            hovertemplate=('Pixel (%{customdata[0]:.0f}, %{customdata[1]:.0f})'
                           '<br>Lon %{lon:.4f}, lat %{lat:.4f}'
                           '<br>' + escape(variable) + ': %{customdata[3]:.5g}'
                           '<br>Months with plankton coverage: %{customdata[2]:.0f}'
                           '<br>Maximum plankton abundance: %{customdata[4]:.5g}<extra></extra>'),
        ))
    subtitle = f'Mean per pixel · {period} · {len(points):,} pixels'
    if positive_only:
        subtitle += ' · positive plankton only'
    fig.update_layout(
        title=dict(text='Norwegian Ocean · ' + escape(variable) + '<br><sup>' + subtitle + '</sup>',
                   x=0.02, xanchor='left'),
        map=dict(style='carto-positron', center=dict(lon=15, lat=67.5), zoom=4.4),
        height=780, margin=dict(l=0, r=0, t=90, b=15),
        legend=dict(orientation='h', x=0.02, y=0.02, bgcolor='rgba(255,255,255,0.9)'),
        font=dict(family='Arial, sans-serif'),
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--start-date')
    parser.add_argument('--end-date')
    parser.add_argument('--variable', action='append')
    parser.add_argument('--map', nargs='?', const=DEFAULT_MAP, type=Path, metavar='HTML',
                        help='Save and open an interactive map; optionally specify its HTML path')
    parser.add_argument('--map-variable', default='plankton_abundance')
    parser.add_argument('--map-month', help='Map one month (YYYY-MM), without changing df')
    parser.add_argument('--map-positive-only', action='store_true',
                        help='Compatibility flag: zero-abundance rows are now always excluded')
    parser.add_argument('--no-browser', action='store_true', help='Save the map without opening it')
    args = parser.parse_args()
    variables = args.variable
    if args.map and variables:
        variables = list(dict.fromkeys(variables + [args.map_variable, 'plankton_abundance']))
    frame = load_dataframe(args.database, args.start_date, args.end_date, variables)
    print(f'df: {len(frame):,} rows × {len(frame.columns)} columns')
    print(f'Memory: {frame.memory_usage(deep=True).sum() / 1e9:.2f} GB')
    print(frame.head())
    if args.map:
        try:
            fig = create_map(frame, args.map_variable, args.map_month, args.map_positive_only)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        path = args.map.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        details = (load_dataframe(args.database, args.start_date, args.end_date)
                   if variables else frame)
        write_inspectable_map(fig, details, path)
        print(f'Map: {path.as_uri()}')
        print('Background map tiles require an internet connection.')
        if not args.no_browser:
            import webbrowser
            webbrowser.open(path.as_uri())
    return frame


def pixel_payload(frame):
    """JSON-safe pixel histories, preserving large integer flags exactly."""
    import math
    import numbers
    import pandas as pd

    def scalar(value):
        if pd.isna(value):
            return None
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        if isinstance(value, numbers.Integral):
            return str(value) if abs(value) > 2**53 - 1 else int(value)
        if isinstance(value, numbers.Real):
            return float(value) if math.isfinite(value) else None
        return str(value)

    selected = frame[frame.plankton_abundance.notna()
                     & (frame.plankton_abundance > 0)
                     & frame.plankton_abundance.map(math.isfinite)]
    pixels = {}
    for (row, col), group in selected.sort_values('time').groupby(['row', 'col']):
        pixels[f'{int(row)}:{int(col)}'] = [
            [scalar(value) for value in record]
            for record in group.itertuples(index=False, name=None)]
    return {'columns': list(frame.columns), 'pixels': pixels}


def write_inspectable_map(fig, frame, path):
    """Embed complete retained pixel histories alongside the map, without a server."""
    import json

    payload = json.dumps(pixel_payload(frame), allow_nan=False)
    for character in '<>&\u2028\u2029':
        payload = payload.replace(character, f'\\u{ord(character):04x}')
    template = Path(__file__).with_name('ocean_map_inspector.html').read_text()
    plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id='ocean-map',
                       config={'scrollZoom': True, 'displaylogo': False})
    html = template.replace('<!-- MAP -->', plot).replace('/* PIXEL_DATA */', payload)
    Path(path).write_text(html)


if __name__ == '__main__':
    df = main()
