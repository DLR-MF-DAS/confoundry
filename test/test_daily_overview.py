import numpy as np
import pandas as pd
import pytest
from confoundry.ocean.overview import validation_splits


def test_overview_validation_keeps_months_and_locations_together():
    times = pd.date_range('2009-01-01', '2022-12-01', freq='MS')
    frame = pd.DataFrame({'time': np.repeat(times, 4),
                          'x': np.tile([5.1, 5.2, 7.1, 9.1], len(times)),
                          'y': np.tile([65.1, 65.2, 66.1, 67.1], len(times))})
    # Add spatial groups, including distinct days within each month.
    frame['x'] += np.repeat(np.arange(len(times)) % 3, 4)
    frame.loc[frame.index % 2 == 1, 'time'] += pd.Timedelta(days=12)
    schemes = set()
    for scheme, repeat, fold, train, test in validation_splits(frame):
        schemes.add(scheme)
        assert not set(train).intersection(test)
        a, b = frame.iloc[train], frame.iloc[test]
        if scheme == 'Held-out months':
            assert not set(a.time.dt.to_period('M')).intersection(b.time.dt.to_period('M'))
        elif scheme == 'Later years':
            assert a.time.max() < b.time.min()
        else:
            spatial_a = set(zip(np.floor(a.x), np.floor(a.y)))
            spatial_b = set(zip(np.floor(b.x), np.floor(b.y)))
            assert spatial_a.isdisjoint(spatial_b)
    assert schemes == {'Held-out months', 'Later years', 'Held-out locations'}


def test_overview_refuses_tiny_forward_evaluation():
    frame = pd.DataFrame({'time': pd.date_range('2009-01-01', periods=12, freq='MS'),
                          'x': np.arange(12), 'y': np.arange(12)})
    with pytest.raises(ValueError, match='Insufficient observations'):
        validation_splits(frame)
