import importlib
from pathlib import Path

import numpy as np
import pandas as pd


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('confoundry.ocean.forest')


def test_inputs_keep_season_and_exclude_leakage_and_deep_chlorophyll(monkeypatch):
    forest = module(monkeypatch)
    frame = pd.DataFrame({
        'time': pd.date_range('2010-01-01', periods=24, freq='MS'),
        'year': np.arange(24), 'month': np.arange(24), 'x': np.arange(24),
        'row': np.arange(24), 'WQSF': np.arange(24),
        'plankton_abundance': np.arange(24), 'abundance_herbivore': np.arange(24),
        'chl_0p51m': np.arange(24.), 'chl_9p82m': np.arange(24.) + 2,
        'chl_13p99m': 1000., 'usi': 0., 'CHL_NN': np.nan,
        'uo': np.arange(24.), 'vo': np.arange(24.) * 2,
    })
    prepared = forest.prepare_inputs(frame)
    np.testing.assert_allclose(prepared.chl_mean_le10m, np.arange(24.) + 1)
    selected, _ = forest.eligible_features(prepared)
    assert set(selected) == {'chl_mean_le10m','month_sin','month_cos','uo','vo','current_speed'}
    np.testing.assert_allclose(prepared.month_sin**2 + prepared.month_cos**2, 1)


def test_forward_folds_never_train_on_future_or_split_dates(monkeypatch):
    forest = module(monkeypatch)
    frame = pd.DataFrame({'time': pd.date_range('2008-01-01','2020-12-01',freq='MS').repeat(2)})
    folds = forest.forward_folds(frame)
    seen = set()
    for train, validation in folds:
        assert frame.iloc[train].time.max() < frame.iloc[validation].time.min()
        assert not seen.intersection(validation)
        seen.update(validation)
        assert not set(frame.iloc[train].time).intersection(frame.iloc[validation].time)


def test_contemporaneous_folds_hold_whole_months_out_once(monkeypatch):
    module(monkeypatch)
    report = importlib.import_module('confoundry.ocean.variables')
    frame = pd.DataFrame({'time': pd.date_range('2008-01-01',periods=30,freq='MS').repeat(3)})
    counts = np.zeros(len(frame), dtype=int)
    for train, test in report.month_folds(frame, 42):
        assert not set(frame.iloc[train].time).intersection(frame.iloc[test].time)
        counts[test] += 1
    np.testing.assert_array_equal(counts, 1)
