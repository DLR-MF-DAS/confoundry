"""Fit an interpretable, additive PyKAN plankton index with a temporal holdout.

A one-layer KAN with one cubic spline interval and an identity residual is
exactly an additive cubic polynomial inside its grid. We export that polynomial
and verify it against the network, so prediction needs NumPy, not PyTorch.

Population: observed positive-abundance pixel-months only. Zero total abundance
is missing in this dataset; this model does not estimate occurrence.
"""

import argparse
import copy
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = ROOT / 'data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb'
TARGET = 'plankton_abundance'
EXCLUDED = {'time', 'year', 'month', 'row', 'col', 'x', 'y', 'month_sin', 'month_cos', 'WQSF', TARGET}
ENVIRONMENTAL_INPUTS = {
    'spar': 'Surface photosynthetically active radiation: light availability',
    'mlotst': 'Mixed-layer thickness: vertical mixing and light environment',
    'thetao': 'Mean temperature at depths <=10 m: thermal environment',
    'so': 'Mean salinity at depths <=10 m: water-mass and freshwater conditions',
}


def choose_environmental_features(train, maximum=4):
    """Use a prespecified physical subset; never rank it using target values."""
    if maximum < 1:
        raise ValueError('max-features must be positive')
    selected, audit = [], []
    for name, rationale in ENVIRONMENTAL_INPUTS.items():
        x = (pd.to_numeric(train[name], errors='coerce') if name in train
             else pd.Series(np.nan, index=train.index))
        x = x.replace([np.inf, -np.inf], np.nan)
        coverage = float(x.notna().mean())
        eligible = coverage >= 0.8 and x.nunique() >= 5
        keep = eligible and len(selected) < maximum
        reason = ('selected' if keep else 'feature limit' if eligible
                  else 'insufficient coverage or variation')
        if keep:
            selected.append(name)
        audit.append({'feature': name, 'rationale': rationale,
                      'train_coverage': coverage, 'selected': keep, 'reason': reason})
    if not selected:
        raise ValueError('No sufficiently observed, varying curated environmental predictors')
    return selected, audit


def split_data(frame, validation_start, test_start):
    """Keep entire dates together; later data never enters training."""
    validation_start, test_start = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if validation_start >= test_start:
        raise ValueError('validation-start must precede test-start')
    return {
        'train': frame[frame.time < validation_start].copy(),
        'validation': frame[(frame.time >= validation_start) & (frame.time < test_start)].copy(),
        'test': frame[frame.time >= test_start].copy(),
    }


def choose_features(train, maximum=4):
    """Rank training-only associations, excluding target components/coordinates."""
    if maximum < 1:
        raise ValueError('max-features must be positive')
    candidates = [c for c in train.select_dtypes(include='number').columns
                  if c not in EXCLUDED and not c.startswith('abundance_')]
    ranked = []
    clean = {}
    for name in candidates:
        x = train[name].astype(float).replace([np.inf, -np.inf], np.nan)
        if x.notna().mean() < 0.8 or x.nunique() < 5:
            continue
        x = x.fillna(x.median())
        clean[name] = x
        score = float(spearmanr(x, train[TARGET]).statistic)
        if np.isfinite(score):
            ranked.append((name, score))
    ranked.sort(key=lambda item: (-abs(item[1]), item[0]))
    selected = []
    for name, score in ranked:
        if any(abs(float(spearmanr(clean[name], clean[other]).statistic)) > 0.9
               for other in selected):
            continue
        selected.append(name)
        if len(selected) == maximum:
            break
    if not selected:
        raise ValueError('No sufficiently observed, varying environmental predictors')
    return selected, [{'feature': n, 'train_spearman': s, 'selected': n in selected}
                      for n, s in ranked]


def fit_scaling(train, features):
    scaling = {}
    for name in features:
        x = train[name].astype(float).replace([np.inf, -np.inf], np.nan)
        low, high = x.quantile([0.01, 0.99])
        if high <= low:
            low, high = x.min(), x.max()
        if high <= low:
            raise ValueError(f'Constant predictor: {name}')
        scaling[name] = {'median': float(x.median()), 'low': float(low), 'high': float(high)}
    return scaling


def transform(frame, features, scaling):
    if not features:
        return np.empty((len(frame), 0))
    columns = []
    for name in features:
        p = scaling[name]
        x = frame[name].to_numpy(dtype=float, na_value=np.nan)
        x = np.where(np.isfinite(x), x, p['median'])
        columns.append(1.9 * (np.clip(x, p['low'], p['high']) - p['low'])
                       / (p['high'] - p['low']) - 0.95)
    return np.column_stack(columns)


def evaluate_polynomial(z, coefficients):
    result = np.full(len(z), coefficients['intercept'], dtype=float)
    for j, powers in enumerate(coefficients['powers']):
        for power, coefficient in enumerate(powers, start=1):
            result += coefficient * z[:, j] ** power
    return result


def predict_index(frame, model_path):
    """Calculate the saved index using environmental columns only (no PyTorch)."""
    model = json.loads(Path(model_path).read_text())
    z = transform(frame, model['features'], model['scaling'])
    log_index = evaluate_polynomial(z, model['polynomial'])
    return np.expm1(np.clip(log_index, 0, model['log_prediction_ceiling']))


def write_calculator(model_spec, output):
    """Export an independently runnable calculator requiring only Python."""
    header = ('"""Calculate the fitted monthly plankton index.\n'
              'Use calculate_index({feature_name: value, ...}) or --help.\n'
              'Training population and units must match the model metadata.\n"""\n'
              'import argparse\nimport json\nimport math\n\n'
              'MODEL = json.loads(' + repr(json.dumps(model_spec, allow_nan=False)) + ')\n\n')
    implementation = '''def calculate_index(values):
    total = MODEL['polynomial']['intercept']
    for name, powers in zip(MODEL['features'], MODEL['polynomial']['powers']):
        scale = MODEL['scaling'][name]
        value = values[name]
        value = float(value) if value is not None else scale['median']
        if not math.isfinite(value):
            value = scale['median']
        value = min(scale['high'], max(scale['low'], value))
        z = 1.9 * (value - scale['low']) / (scale['high'] - scale['low']) - 0.95
        total += sum(coefficient * z**power for power, coefficient in enumerate(powers, 1))
    return math.expm1(min(MODEL['log_prediction_ceiling'], max(0, total)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for feature in MODEL['features']:
        parser.add_argument('--' + feature, type=float, required=True)
    print(calculate_index(vars(parser.parse_args())))
'''
    Path(output).write_text(header + implementation)


def train_kan(x_train, y_train, x_validation, y_validation, *, epochs, penalty, seed):
    import torch
    from kan import KAN

    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    model = KAN(width=[x_train.shape[1], 1], grid=1, k=3, base_fun='identity',
                symbolic_enabled=False, affine_trainable=True, auto_save=False,
                seed=seed, grid_range=[-1, 1])
    model.speed()
    tx, ty, vx, vy = [torch.as_tensor(a, dtype=torch.float64)
                      for a in (x_train, y_train[:, None], x_validation, y_validation[:, None])]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=penalty)
    best_loss, best_state, best_epoch = float('inf'), None, 0
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = ((model(tx) - ty) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite KAN training loss')
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                val_loss = float(((model(vx) - vy) ** 2).mean())
            history.append({'epoch': epoch, 'train_mse': float(loss.detach()),
                            'validation_mse': val_loss, 'penalty': penalty})
            if val_loss < best_loss - 1e-8:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= 150:
                break
    if best_state is None:
        raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(best_state)
    return model, best_loss, best_epoch, history


def export_polynomial(model, feature_count, target_mean, target_scale):
    """Recover the exact polynomial on [-.95,.95], including output scaling."""
    import torch

    with torch.no_grad():
        baseline = float(model(torch.zeros((1, feature_count)))[0, 0])
        grid = np.linspace(-0.95, 0.95, 41)
        powers = []
        for j in range(feature_count):
            probe = np.zeros((len(grid), feature_count))
            probe[:, j] = grid
            values = model(torch.as_tensor(probe)).numpy().ravel() - baseline
            design = np.column_stack([grid, grid**2, grid**3])
            powers.append((np.linalg.lstsq(design, values, rcond=None)[0] * target_scale).tolist())
        coefficients = {'intercept': baseline * target_scale + target_mean, 'powers': powers}
        check = np.random.default_rng(391).uniform(-0.95, 0.95, size=(1000, feature_count))
        expected = model(torch.as_tensor(check)).numpy().ravel() * target_scale + target_mean
    actual = evaluate_polynomial(check, coefficients)
    error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, rtol=1e-7, atol=1e-7):
        raise RuntimeError(f'Polynomial does not reproduce the KAN: maximum error {error}')
    return coefficients, error


def metrics(observed, predicted):
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    varying = np.ptp(observed) > 0 and np.ptp(predicted) > 0
    return {'n': len(observed),
            'pearson_r': float(pearsonr(observed, predicted).statistic) if varying else None,
            'spearman_rho': float(spearmanr(observed, predicted).statistic) if varying else None,
            'r2': float(r2_score(observed, predicted)),
            'log1p_r2': float(r2_score(np.log1p(observed), np.log1p(predicted))),
            'rmse': float(np.sqrt(mean_squared_error(observed, predicted))),
            'mae': float(mean_absolute_error(observed, predicted))}


def correlation_interval(test, predictions, seed):
    """Bootstrap whole months, not independent neighboring pixel observations."""
    groups = [np.flatnonzero(test.time.to_numpy() == time) for time in test.time.unique()]
    rng = np.random.default_rng(seed)
    values = []
    y = test[TARGET].to_numpy()
    for _ in range(1000):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if np.ptp(y[indices]) > 0 and np.ptp(predictions[indices]) > 0:
            values.append(float(pearsonr(y[indices], predictions[indices]).statistic))
    return np.quantile(values, [0.025, 0.975]).tolist() if values else None


def plot_result(test, predictions, scores, interval, output,
                stem='heldout_correlation', label='KAN index'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
    observed = test[TARGET].to_numpy()
    for ax, logged in zip(axes, [False, True]):
        x, y = (np.log1p(observed), np.log1p(predictions)) if logged else (observed, predictions)
        ax.scatter(x, y, color='#167c80', s=35, alpha=0.8, edgecolors='white', linewidths=0.4)
        limit = max(float(x.max()), float(y.max())) * 1.06
        ax.plot([0, limit], [0, limit], '--', color='#9b6a48', lw=1, label='Perfect prediction')
        ax.set(xlim=(0, limit), ylim=(0, limit),
               xlabel='Observed ln(1 + abundance)' if logged else 'Observed abundance (individuals/m³)',
               ylabel='Index: ln(1 + predicted abundance)' if logged else label + ' (predicted individuals/m³)',
               title='Log scale' if logged else 'Original abundance scale')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.15)
        ax.legend(loc='lower right', frameon=False)
    r = scores['pearson_r']
    rho = scores['spearman_rho']
    annotation = f'n = {len(test)}\nPearson r = {r:.3f}\nSpearman ρ = {rho:.3f}\nR² = {scores["r2"]:.3f}' if r is not None else f'n = {len(test)}; constant predictions'
    if interval:
        annotation += f'\n95% monthly-bootstrap r CI\n[{interval[0]:.3f}, {interval[1]:.3f}]'
    axes[0].text(0.04, 0.96, annotation, transform=axes[0].transAxes, va='top', fontsize=10,
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
    years = f'{test.time.min():%Y}–{test.time.max():%Y}'
    population = 'zero abundance treated as missing; no occurrence claim'
    fig.suptitle(f'{label} · held-out {years}\n{population}', fontsize=14)
    fig.savefig(output / (stem + '.png'), dpi=180)
    fig.savefig(output / (stem + '.pdf'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/norwegian_ocean/kan_index')
    parser.add_argument('--validation-start', default='2016-01-01')
    parser.add_argument('--test-start', default='2021-01-01')
    parser.add_argument('--max-features', type=int, default=4)
    parser.add_argument('--feature-selection', choices=['environmental', 'association'],
                        default='environmental',
                        help='Default: curated light, mixing, temperature and salinity inputs; '
                             'association restores exploratory correlation ranking')
    parser.add_argument('--max-rows-per-split', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prune-tolerance', type=float, default=0.05,
                        help='Maximum relative validation log-MSE increase allowed during pruning')
    args = parser.parse_args()
    if args.epochs < 1 or args.max_rows_per_split < 20:
        parser.error('epochs must be positive and max-rows-per-split at least 20')
    if not np.isfinite(args.prune_tolerance) or args.prune_tolerance < 0:
        parser.error('prune-tolerance must be finite and nonnegative')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'index.json').exists():
        parser.error('Output already contains a fitted index; choose a new --output directory')
    with duckdb.connect(str(args.database), read_only=True) as con:
        frame = con.execute(f'SELECT * FROM norwegian_ocean WHERE {TARGET} > 0 '
                            f'AND isfinite({TARGET}) ORDER BY time,row,col').fetchdf()
    splits = split_data(frame, args.validation_start, args.test_start)
    counts = {key: len(value) for key, value in splits.items()}
    for key, subset in splits.items():
        if len(subset) < 20:
            raise ValueError(f'{key} has only {len(subset)} rows; choose different date boundaries')
        if len(subset) > args.max_rows_per_split:
            splits[key] = subset.sample(args.max_rows_per_split, random_state=args.seed).sort_values(['time','row','col'])
    train, validation, test = (splits[key] for key in ['train', 'validation', 'test'])
    selector = (choose_environmental_features if args.feature_selection == 'environmental'
                else choose_features)
    features, ranking = selector(train, args.max_features)
    scaling = fit_scaling(train, features)
    x = {key: transform(value, features, scaling) for key, value in splits.items()}
    log_y = np.log1p(train[TARGET].to_numpy())
    target_mean, target_scale = float(log_y.mean()), float(log_y.std())
    if target_scale == 0:
        raise ValueError('Training abundance is constant')
    y_train = (log_y - target_mean) / target_scale
    y_validation = (np.log1p(validation[TARGET].to_numpy()) - target_mean) / target_scale
    print('Split sizes:', {key: len(value) for key, value in splits.items()}, flush=True)
    print('Training-selected predictors:', features, flush=True)
    candidates, histories = [], []
    for penalty in [0.0, 0.001, 0.01]:
        model, loss, epoch, history = train_kan(x['train'], y_train, x['validation'], y_validation,
                                               epochs=args.epochs, penalty=penalty, seed=args.seed)
        coefficients, error = export_polynomial(model, len(features), target_mean, target_scale)
        candidates.append((loss, penalty, epoch, coefficients, error))
        histories.extend(history)
        print(f'penalty={penalty:g}: validation standardized-log MSE={loss:.4f}, best epoch={epoch}', flush=True)
    loss, penalty, epoch, polynomial, export_error = min(candidates, key=lambda item: item[0])
    # Ceiling is derived solely from training data and bounds extreme exponentiation.
    ceiling = float(np.log1p(train[TARGET].max() * 10))
    model_spec = {'features': features, 'scaling': scaling, 'polynomial': polynomial,
                  'feature_selection': args.feature_selection,
                  'log_prediction_ceiling': ceiling, 'positive_only': True,
                  'zero_abundance_is_missing': True,
                  'architecture': 'PyKAN [n_features, 1], grid=1, k=3, identity residual; fixed grid',
                  'formula': 'index = expm1(clip(b + sum_j sum_p coefficient[j,p] * z_j**p, 0, ceiling))',
                  'z_definition': 'z_j = 1.9*(clip(fill_missing(x_j, median_j), low_j, high_j)-low_j)/(high_j-low_j)-0.95',
                  'preprocessing': 'Training-only medians and 1st/99th percentile clipping; no geographic/calendar/target-component predictors',
                  'validation_start': args.validation_start, 'test_start': args.test_start,
                  'selected_penalty': penalty, 'selected_epoch': epoch,
                  'polynomial_max_log_error': export_error, 'seed': args.seed,
                  'max_rows_per_split': args.max_rows_per_split}
    model_path = args.output / 'index.json'
    model_path.write_text(json.dumps(model_spec, indent=2, allow_nan=False) + '\n')
    write_calculator(model_spec, args.output / 'index_calculator.py')
    predictions = {key: predict_index(value, model_path) for key, value in splits.items()}
    scores = {key: metrics(value[TARGET], predictions[key]) for key, value in splits.items()}
    ridge = Ridge(alpha=1).fit(x['train'], log_y)
    ridge_predictions = np.expm1(np.clip(ridge.predict(x['test']), 0, ceiling))
    scores['test_ridge_baseline'] = metrics(test[TARGET], ridge_predictions)
    scores['test_constant_baseline'] = metrics(test[TARGET], np.full(len(test), np.expm1(target_mean)))
    interval = correlation_interval(test, predictions['test'], args.seed)
    report = {'population': 'positive abundance only; zero abundance is missing',
              'eligible_counts': counts, 'sampled_counts': {key: len(value) for key, value in splits.items()},
              'features': features, 'scores': scores, 'test_pearson_month_bootstrap_95ci': interval,
              'feature_selection': args.feature_selection,
              'selection': 'Feature selection and scaling use training only; early stopping and penalty selection use validation only',
              'evaluation_scope': 'Temporal holdout; pixels may recur across splits. Does not establish spatial transfer or causality.',
              'source_database': str(args.database.resolve()), 'polynomial_max_log_error': export_error}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    pd.DataFrame(ranking).to_csv(args.output / 'feature_selection.csv', index=False)
    pd.DataFrame(histories).to_csv(args.output / 'training_history.csv', index=False)
    outputs = []
    for key, subset in splits.items():
        result = subset[['time','row','col','x','y',TARGET]].copy()
        result['split'], result['plankton_index'] = key, predictions[key]
        outputs.append(result)
    pd.concat(outputs).to_csv(args.output / 'predictions.csv', index=False)
    equation = [model_spec['formula'], model_spec['z_definition'], '', f'b = {polynomial["intercept"]:.12g}']
    for name, powers in zip(features, polynomial['powers']):
        equation.append(name + ': ' + ' + '.join(f'({value:.12g})*z^{p}' for p, value in enumerate(powers,1)))
        equation.append('  ' + json.dumps(scaling[name]))
    equation.extend(['', f'Log-output ceiling = {ceiling:.12g}',
                     'Apply to the same monthly variables/units as the source database.',
                     'Positive-only fits estimate magnitude conditional on positive abundance, not presence.'])
    (args.output / 'index_formula.txt').write_text('\n'.join(equation) + '\n')
    plot_result(test, predictions['test'], scores['test'], interval, args.output)
    from confoundry.plankton_pruning import prune_saved_index
    prune_saved_index(args.database, model_path, args.output, args.prune_tolerance)
    print(json.dumps(report, indent=2), flush=True)
    print('Saved index and held-out graph to', args.output, flush=True)


if __name__ == '__main__':
    main()
