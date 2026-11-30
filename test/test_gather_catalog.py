import json

import duckdb
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin, Affine

from confoundry.gather_catalog import gather_catalog_to_database, sample_raster


def raster(path, values, transform=None, scale=1, offset=0):
    array = np.asarray(values, dtype='int16')
    with rasterio.open(path, 'w', driver='GTiff', height=array.shape[0],
                       width=array.shape[1], count=1, dtype=array.dtype,
                       crs='EPSG:4326', transform=transform or from_origin(0, 2, 1, 1),
                       nodata=-9999) as dst:
        dst.write(array, 1)
        dst.scales = (scale,)
        dst.offsets = (offset,)


def catalog(tmp_path, records):
    frame = pd.DataFrame(records, columns=['variable_name', 'acquisition_time', 'file_name'])
    frame['acquisition_time'] = pd.to_datetime(frame.acquisition_time)
    frame['location_nickname'] = 'ocean'
    frame['data_source'] = 'test'
    frame['frequency'] = 'daily'
    frame['root_dir'] = '.'
    frame['download_status'] = 'success'
    frame['catalog_id'] = [str(i) for i in range(len(frame))]
    path = tmp_path / 'catalog.duckdb'
    with duckdb.connect(str(path)) as con:
        con.register('frame', frame)
        con.execute('CREATE TABLE geotiff_catalog AS SELECT * FROM frame')
    return path


def test_south_up_mask_and_scale(tmp_path):
    path = tmp_path / 'south.tif'
    raster(path, [[30, -9999], [10, 20]], Affine(1, 0, 0, 0, 1, 0), 2, 1)
    grid = dict(x=np.array([0.5, 1.5, 0.5, 1.5, 5]),
                y=np.array([1.5, 1.5, 0.5, 0.5, 5]), crs='EPSG:4326')
    np.testing.assert_allclose(sample_raster(path, grid), [21, 41, 61, np.nan, np.nan])


def test_flag_bits_preserve_uint64_precision(tmp_path):
    path = tmp_path / 'flags.tif'
    value = 2**55 + 1
    with rasterio.open(path, 'w', driver='GTiff', height=1, width=1, count=1,
                       dtype='uint64', crs='EPSG:4326',
                       transform=from_origin(0, 2, 1, 1)) as dst:
        dst.write(np.array([[value]], dtype=np.uint64), 1)
    grid = dict(x=np.array([0.5]), y=np.array([1.5]), crs='EPSG:4326')
    assert sample_raster(path, grid, bitmask=True)[0] == value


def test_integer_flags_stored_as_float(tmp_path):
    path = tmp_path / 'float_flags.tif'
    with rasterio.open(path, 'w', driver='GTiff', height=1, width=2, count=1,
                       dtype='float32', crs='EPSG:4326', nodata=0,
                       transform=from_origin(0, 2, 1, 1)) as dst:
        dst.write(np.array([[1, 0]], dtype=np.float32), 1)
    grid = dict(x=np.array([0.5, 1.5]), y=np.array([1.5, 1.5]), crs='EPSG:4326')
    values = sample_raster(path, grid, bitmask=True)
    assert values[0] == 1
    assert values.mask.tolist() == [False, True]


def test_monthly_equal_day_weighting_and_missing_variable(tmp_path):
    for name, values in [('a', [[2, -9999]]), ('b', [[4, 6]]), ('c', [[9, 12]]),
                         ('d', [[20, 30]]), ('flag', [[1, 4]]), ('flag2', [[2, 4]])]:
        raster(tmp_path / (name + '.tif'), values)
    db = catalog(tmp_path, [
        ('ref', '2020-01-01 00:00', 'a.tif'),
        ('ref', '2020-01-01 12:00', 'b.tif'),
        ('ref', '2020-01-02 00:00', 'c.tif'),
        ('ref', '2020-02-01 00:00', 'd.tif'),
        ('quality', '2020-01-01 00:00', 'flag.tif'),
        ('quality', '2020-01-02 00:00', 'flag2.tif'),
    ])
    out = tmp_path / 'gathered.duckdb'
    result = gather_catalog_to_database(db, out, tmp_path, 'ocean', 'ref', 'monthly',
                                       reducers={'quality': 'bitwise_or'}, max_workers=2)
    assert result['rows'] == 4
    with duckdb.connect(str(out), read_only=True) as con:
        df = con.execute('SELECT * FROM ocean ORDER BY time, row, col').fetchdf()
        settings = json.loads(con.execute('SELECT settings FROM gather_metadata').fetchone()[0])
        assert con.execute('SELECT count(*) FROM source_catalog').fetchone()[0] == 6
    np.testing.assert_allclose(df.ref, [6, 9, 20, 30])
    assert df.quality.iloc[:2].tolist() == [3, 4]
    assert df.quality.iloc[2:].isna().all()
    assert settings['temporal_resolution'] == 'monthly'
    assert df.time.nunique() == 2
    with pytest.raises(FileExistsError):
        gather_catalog_to_database(db, out, tmp_path, 'ocean', 'ref', 'monthly')


def test_daily_date_filter_and_missing_file(tmp_path):
    raster(tmp_path / 'a.tif', [[1]])
    db = catalog(tmp_path, [('ref', '2020-01-01', 'missing.tif'),
                            ('ref', '2020-01-02', 'a.tif')])
    out = tmp_path / 'daily.duckdb'
    result = gather_catalog_to_database(db, out, tmp_path, 'ocean', 'ref', 'daily',
                                       start_date='2020-01-02', end_date='2020-01-02')
    assert result['rows'] == 1
    with duckdb.connect(str(out), read_only=True) as con:
        assert con.execute('SELECT day(time), ref FROM ocean').fetchone() == (2, 1)
    with pytest.raises(FileNotFoundError, match='rasters missing'):
        gather_catalog_to_database(db, tmp_path/'missing.duckdb', tmp_path,
                                   'ocean', 'ref', 'daily')
