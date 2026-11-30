import importlib.util
from pathlib import Path

import duckdb
import pandas as pd

from confoundry.ocean.data import load_dataframe
from confoundry.ocean.maps import map_points, create_map, pixel_payload, write_inspectable_map
from types import SimpleNamespace
loader = SimpleNamespace(load_dataframe=load_dataframe, map_points=map_points,
                         create_map=create_map, pixel_payload=pixel_payload,
                         write_inspectable_map=write_inspectable_map)


def test_loader_and_map_exclude_zero_even_from_legacy_database(tmp_path):
    frame = pd.DataFrame({
        'time': pd.to_datetime(['2020-01-01', '2020-02-01', '2020-03-01']),
        'year': [2020] * 3, 'month': [1, 2, 3], 'row': [0] * 3, 'col': [0] * 3,
        'x': [10.] * 3, 'y': [67.] * 3, 'temperature': [5., 100., 100.],
        'plankton_abundance': [2., 0., None],
    })
    path = tmp_path / 'legacy.duckdb'
    with duckdb.connect(str(path)) as con:
        con.register('frame', frame)
        con.execute('CREATE TABLE norwegian_ocean AS SELECT * FROM frame')
    loaded = loader.load_dataframe(path, variables=['temperature'])
    assert len(loaded) == 1
    assert loaded.temperature.tolist() == [5.]
    assert loader.load_dataframe(path, start_date='2020-02-01').empty
    points, _ = loader.map_points(frame, variable='temperature')
    assert points.value.tolist() == [5.]
    assert points.months.tolist() == [1]


def test_pixel_history_preserves_columns_dates_and_integer_precision(tmp_path):
    import json
    import re

    frame = pd.DataFrame({
        'time': pd.to_datetime(['2020-02-01', '2020-01-01', '2020-03-01']),
        'row': [47] * 3, 'col': [14] * 3, 'x': [10.] * 3, 'y': [67.] * 3,
        'plankton_abundance': [2., 3., 0.], 'temperature': [float('nan'), 5., 100.],
        'flags': pd.Series([2**63 + 1] * 3, dtype='uint64'),
        'label': ['</script><script>bad()</script>'] * 3,
    })
    payload = loader.pixel_payload(frame)
    assert payload['columns'] == list(frame.columns)
    records = payload['pixels']['47:14']
    assert len(records) == 2
    assert records[0][0] == '2020-01-01T00:00:00'
    assert records[1][6] is None
    assert records[0][7] == str(2**63 + 1)
    # A map of one month still embeds the complete retained pixel history.
    fig = loader.create_map(frame, month='2020-02')
    # Browser inspector requires plain arrays, not Plotly's binary ndarray encoding.
    assert isinstance(fig.to_plotly_json()['data'][0]['customdata'], (list, tuple))
    output = tmp_path / 'map.html'
    loader.write_inspectable_map(fig, frame, output)
    html = output.read_text()
    embedded = re.search(r'const data = (.*);\nconst columns', html).group(1)
    assert '<script>' not in embedded
    assert json.loads(embedded) == payload
    assert "map.on('plotly_click'" in html
