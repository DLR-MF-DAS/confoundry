import json

import duckdb
import pandas as pd
import pytest

from confoundry.simplify_ocean import PLANKTON, simplify_database


def test_depth_means_plankton_sum_and_pixel_time_filter(tmp_path):
    source = tmp_path / 'raw.duckdb'
    # Same pixel at different dates: no propagation of availability across time.
    frame = pd.DataFrame({
        'time': pd.date_range('2020-01-01', periods=4, freq='MS'),
        'row': [0] * 4, 'col': [0] * 4,
        'thetao_depth_1m': [2., 8., None, 1.],
        'thetao_depth_10m': [4., None, None, 1.],
        'thetao_depth_10.1m': [999.] * 4,
        'chl_13p99m': [5.] * 4,  # CHLA depths are outside the CMEMS rule.
    })
    for i, name in enumerate(PLANKTON):
        frame[name] = [float(i + 1), 0., 1., 1.]
    frame.loc[3, PLANKTON[0]] = None
    frame.loc[0, PLANKTON[0]] = 0.  # An individual feeding group can be absent.
    catalog = pd.DataFrame({'data_source': ['CMEMS'] * 3 + ['DIVE_CHLA'],
                            'variable_name': ['thetao_depth_1m', 'thetao_depth_10m',
                                              'thetao_depth_10.1m', 'chl_13p99m']})
    with duckdb.connect(str(source)) as con:
        con.register('frame', frame)
        con.register('catalog', catalog)
        con.execute('CREATE TABLE norwegian_ocean AS SELECT * FROM frame')
        con.execute('CREATE TABLE source_catalog AS SELECT * FROM catalog')
        con.execute("CREATE TABLE gather_metadata AS SELECT '{}'::JSON AS settings")
    output = tmp_path / 'simple.duckdb'
    report = simplify_database(source, output)
    with duckdb.connect(str(output), read_only=True) as con:
        df = con.execute('SELECT * FROM norwegian_ocean ORDER BY time').fetchdf()
        recipe = json.loads(con.execute('SELECT settings FROM preprocessing_metadata').fetchone()[0])
    assert df.plankton_abundance.tolist() == [14., 5.]
    assert df.thetao.iloc[0] == 3.
    assert pd.isna(df.thetao.iloc[1])
    assert df.chl_13p99m.tolist() == [5.] * 2
    assert not any('_depth_' in col or col.startswith('abundance_') for col in df.columns)
    assert report['rows'] == 2
    assert recipe['zero_abundance_is_missing'] is True
    assert recipe['excluded_deep_columns'] == ['thetao_depth_10.1m']
    with duckdb.connect(str(source), read_only=True) as con:
        assert con.execute('SELECT count(*) FROM norwegian_ocean').fetchone()[0] == 4
    with pytest.raises(FileExistsError):
        simplify_database(source, output)
