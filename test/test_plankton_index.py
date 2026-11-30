import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from confoundry.plankton_index import (
    choose_features, choose_environmental_features, evaluate_polynomial, export_polynomial, fit_scaling, metrics,
    predict_index, split_data, train_kan, transform, write_calculator,
)


def test_environmental_selection_is_target_independent_and_checks_coverage():
    train = pd.DataFrame({name: np.arange(20.) for name in
                          ['spar', 'mlotst', 'thetao', 'so', 'chl_13p99m',
                           'abundance_herbivore', 'plankton_abundance']})
    features, audit = choose_environmental_features(train)
    assert features == ['spar', 'mlotst', 'thetao', 'so']
    train['plankton_abundance'] = np.nan
    assert choose_environmental_features(train)[0] == features
    train['so'] = np.nan
    train['mlotst'] = 1.
    assert choose_environmental_features(train)[0] == ['spar', 'thetao']
    assert choose_environmental_features(train, maximum=1)[0] == ['spar']
    assert all(item['train_coverage'] == 1 for item in audit)


def test_time_split_and_target_leakage_exclusion():
    frame = pd.DataFrame({'time': pd.to_datetime(['2015-12-01', '2016-01-01',
                                                 '2020-12-01', '2021-01-01']),
                          'row': [0] * 4})
    parts = split_data(frame, '2016-01-01', '2021-01-01')
    assert [len(parts[k]) for k in ['train', 'validation', 'test']] == [1, 2, 1]
    with pytest.raises(ValueError):
        split_data(frame, '2021-01-01', '2016-01-01')
    train = pd.DataFrame({'plankton_abundance': np.arange(20.) ** 2,
                          'abundance_herbivore': np.arange(20.) ** 2,
                          'row': np.arange(20), 'year': np.arange(20),
                          'temperature': np.arange(20.), 'constant': 0.,
                          'mostly_missing': [np.nan] * 18 + [1., 2.]})
    assert choose_features(train)[0] == ['temperature']


def test_exported_calculator_matches_predictions_and_training_scaling(tmp_path):
    train = pd.DataFrame({'temperature': [0., 1., 2., 3., 4.]})
    scale = fit_scaling(train, ['temperature'])
    probe = pd.DataFrame({'temperature': [-100., 1., np.nan, 200.]})
    z = transform(probe, ['temperature'], scale)
    np.testing.assert_allclose(z[[0, 2, 3], 0], [-0.95, 0, 0.95], atol=1e-15)
    spec = {'features': ['temperature'], 'scaling': scale,
            'polynomial': {'intercept': 1., 'powers': [[2., -0.3, 0.1]]},
            'log_prediction_ceiling': 5.}
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(spec))
    calculator = tmp_path / 'calculator.py'
    write_calculator(spec, calculator)
    module_spec = importlib.util.spec_from_file_location('calculator', calculator)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    actual = [module.calculate_index(row) for row in probe.to_dict('records')]
    np.testing.assert_allclose(actual, predict_index(probe, path), atol=1e-12)


def test_constant_baseline_has_no_correlation_and_valid_json():
    report = metrics(np.arange(83), np.full(83, 10.123456789))
    assert report['pearson_r'] is None
    assert report['spearman_rho'] is None
    json.dumps(report, allow_nan=False)


def test_kan_learns_and_exports_exact_cubic():
    torch = pytest.importorskip('torch')
    pytest.importorskip('kan')
    rng = np.random.default_rng(15)
    x = rng.uniform(-0.95, 0.95, size=(200, 2))
    y = x[:, 0] ** 2 + 0.5 * x[:, 1]
    model, loss, _, _ = train_kan(x[:140], y[:140], x[140:], y[140:],
                                  epochs=400, penalty=0, seed=42)
    assert loss < 0.01
    polynomial, error = export_polynomial(model, 2, 0, 1)
    assert error < 1e-7
    with torch.no_grad():
        expected = model(torch.tensor(x, dtype=torch.float64)).numpy().ravel()
    np.testing.assert_allclose(evaluate_polynomial(x, polynomial), expected, atol=1e-7)


def test_pruning_removes_unneeded_input_without_mutating_original(tmp_path):
    from confoundry.plankton_pruning import prune_polynomial
    rng = np.random.default_rng(72)
    z = rng.uniform(-0.9, 0.9, (100, 2))
    spec = {'features': ['a', 'b'],
            'scaling': {name: {'low': -0.95, 'high': 0.95, 'median': 0.} for name in ['a', 'b']},
            'polynomial': {'intercept': 2., 'powers': [[2., 0., 0.], [0.001, 0., 0.]]},
            'log_prediction_ceiling': 10., 'polynomial_max_log_error': 0.}
    original = json.dumps(spec, sort_keys=True)
    pruned, history = prune_polynomial(spec, z, 2 + 2 * z[:, 0], tolerance=0)
    assert pruned['features'] == ['a']
    assert pruned['polynomial']['powers'] == [[2., 0., 0.]]
    assert json.dumps(spec, sort_keys=True) == original
    assert 'polynomial_max_log_error' not in pruned
    assert all(row['validation_log_mse'] <= pruned['pruning']['validation_log_mse_budget']
               for row in history)
    path = tmp_path / 'pruned.json'
    path.write_text(json.dumps(pruned))
    actual = predict_index(pd.DataFrame({'a': z[:, 0]}), path)
    np.testing.assert_allclose(actual, np.expm1(2 + 2 * z[:, 0]), atol=1e-12)


def test_pruning_can_export_a_constant_when_inputs_add_no_skill(tmp_path):
    from confoundry.plankton_pruning import prune_polynomial
    z = np.linspace(-0.9, 0.9, 100)[:, None]
    spec = {'features': ['a'], 'scaling': {'a': {'low': -1., 'high': 1., 'median': 0.}},
            'polynomial': {'intercept': 2., 'powers': [[1., 0., 0.]]},
            'log_prediction_ceiling': 10.}
    pruned, _ = prune_polynomial(spec, z, np.full(100, 2.), tolerance=0)
    assert pruned['features'] == []
    path = tmp_path / 'constant.json'
    path.write_text(json.dumps(pruned))
    np.testing.assert_allclose(predict_index(pd.DataFrame(index=range(3)), path), np.expm1(2.))
    with pytest.raises(ValueError):
        prune_polynomial(spec, z, np.full(100, 2.), tolerance=-0.1)
