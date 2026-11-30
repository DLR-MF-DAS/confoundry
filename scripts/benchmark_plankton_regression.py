"""Compare tree regressors on the existing temporal plankton holdout.

Run: uv run python scripts/benchmark_plankton_regression.py
Selection maximizes validation R² in original abundance units. Test scores are
reported only after all candidate choices are fixed. Zero abundance is missing.
"""
import argparse
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from confoundry.plankton_index import (
    DEFAULT_DATABASE, ROOT, TARGET, choose_environmental_features, metrics, split_data,
)


def candidates(seed):
    for name, cls in [('random_forest', RandomForestRegressor), ('extra_trees', ExtraTreesRegressor)]:
        for leaf in [2, 5, 15]:
            for depth in [3, None]:
                params = dict(n_estimators=300, min_samples_leaf=leaf, max_depth=depth,
                              max_features=1.0, random_state=seed, n_jobs=2)
                yield name, cls(**params), params
    for leaf in [5, 15]:
        for depth in [1, 2, 3]:
            params = dict(n_estimators=200, learning_rate=0.03, max_depth=depth,
                          min_samples_leaf=leaf, loss='squared_error', random_state=seed)
            yield 'gradient_boosting', GradientBoostingRegressor(**params), params


def original_predictions(model, x, logged):
    values = model.predict(x)
    return np.maximum(0, np.expm1(values) if logged else values)


def bootstrap_r2(frame, predictions, seed):
    """Sample entire months to retain within-month spatial dependence."""
    groups = list(frame.groupby('time').indices.values())
    rng = np.random.default_rng(seed)
    observed = frame[TARGET].to_numpy()
    scores = []
    for _ in range(2000):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if np.ptp(observed[indices]) > 0:
            scores.append(r2_score(observed[indices], predictions[indices]))
    return np.quantile(scores, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/norwegian_ocean/tree_benchmark')
    parser.add_argument('--validation-start', default='2016-01-01')
    parser.add_argument('--test-start', default='2021-01-01')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if (args.output / 'metrics.json').exists():
        parser.error('Output exists; choose a new --output directory')
    with duckdb.connect(str(args.database), read_only=True) as con:
        frame = con.sql(f'SELECT * FROM norwegian_ocean WHERE {TARGET}>0 '
                        f'AND isfinite({TARGET}) ORDER BY time,row,col').df()
    splits = split_data(frame, args.validation_start, args.test_start)
    if any(len(value) < 20 for value in splits.values()):
        parser.error('Each temporal split must contain at least 20 rows')
    features, _ = choose_environmental_features(splits['train'])
    x = {k: v[features].replace([np.inf, -np.inf], np.nan) for k, v in splits.items()}
    y = {k: v[TARGET].to_numpy() for k, v in splits.items()}
    winners, trials = {}, []
    for logged in [False, True]:
        for family, estimator, params in candidates(args.seed):
            model = make_pipeline(SimpleImputer(strategy='median'), estimator)
            model.fit(x['train'], np.log1p(y['train']) if logged else y['train'])
            prediction = original_predictions(model, x['validation'], logged)
            score = float(r2_score(y['validation'], prediction))
            trial = dict(family=family, target_transform='log1p' if logged else 'raw',
                         validation_r2=score, parameters=params)
            trials.append(trial)
            if family not in winners or score > winners[family][0]['validation_r2']:
                winners[family] = trial, model, logged
    # Freeze the choice before computing any test scores; no train+validation refit.
    selected = max(winners, key=lambda name: winners[name][0]['validation_r2'])
    scores, predictions = {}, {}
    for family, (trial, model, logged) in winners.items():
        predictions[family] = original_predictions(model, x['test'], logged)
        scores[family] = dict(selection=trial,
                             train=metrics(y['train'], original_predictions(model, x['train'], logged)),
                             validation=metrics(y['validation'], original_predictions(model, x['validation'], logged)),
                             test=metrics(y['test'], predictions[family]),
                             test_r2_month_bootstrap_95ci=bootstrap_r2(splits['test'], predictions[family], args.seed))
    predictions['training_mean'] = np.full(len(y['test']), y['train'].mean())
    scores['training_mean'] = {'test': metrics(y['test'], predictions['training_mean'])}
    report = dict(features=features, split_counts={k: len(v) for k, v in splits.items()},
                  test_months=int(splits['test'].time.nunique()), selected_by_validation=selected,
                  selection='36 candidates; maximize validation R² in original units; train-only imputation; no refit',
                  scope='Positive abundance only. Temporal holdout, with recurring pixels. Previously inspected test period: exploratory comparison, not fresh confirmation.',
                  validation_start=args.validation_start, test_start=args.test_start,
                  source_database=str(args.database.resolve()), seed=args.seed, scores=scores)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.output / 'trials.json').write_text(json.dumps(trials, indent=2, allow_nan=False) + '\n')
    output = splits['test'][['time', 'row', 'col', TARGET]].copy()
    for name, prediction in predictions.items():
        output[name] = prediction
    output.to_csv(args.output / 'test_predictions.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout='constrained')
    limit = max(y['test'].max(), *(p.max() for p in predictions.values())) * 1.05
    for ax, family in zip(axes, winners):
        ax.scatter(y['test'], predictions[family], alpha=.65, s=24)
        ax.plot([0, limit], [0, limit], '--', color='gray')
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='Observed abundance', ylabel='Predicted abundance',
               title=f"{family.replace('_', ' ')}\nTest R² = {scores[family]['test']['r2']:.3f}")
    fig.suptitle(f'Temporal test: {args.test_start} onward · {len(y["test"])} observations\n'
                 f'Chosen using validation: {selected.replace("_", " ")}')
    fig.savefig(args.output / 'test_comparison.png', dpi=170)
    fig.savefig(args.output / 'test_comparison.pdf')
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print('Saved to', args.output)


if __name__ == '__main__':
    main()
