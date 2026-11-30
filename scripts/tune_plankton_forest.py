"""Tune a broad-input random forest using pre-2021 forward validation only.

Run: uv run python scripts/tune_plankton_forest.py
"""
import argparse
import json
from pathlib import Path
import re
import sys

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from confoundry.plankton_index import DEFAULT_DATABASE, TARGET, metrics
from benchmark_plankton_regression import bootstrap_r2, original_predictions

EXCLUDED = {'time', 'year', 'month', 'row', 'col', 'x', 'y', 'WQSF', TARGET}


def prepare_inputs(frame):
    """Stateless transformations only; all learned preprocessing is fold-local."""
    result = frame.copy()
    shallow, chlorophyll = [], []
    for name in frame.columns:
        match = re.fullmatch(r'chl_(\d+)p(\d+)m', name)
        if match:
            chlorophyll.append(name)
            if float(match[1] + '.' + match[2]) <= 10:
                shallow.append(name)
    if shallow:
        result['chl_mean_le10m'] = frame[shallow].replace([np.inf, -np.inf], np.nan).mean(axis=1)
    result = result.drop(columns=chlorophyll)
    # Calculate the pair from time using the same convention as gather_catalog.
    angle = 2 * np.pi * result.time.dt.month / 12
    result['month_sin'], result['month_cos'] = np.sin(angle), np.cos(angle)
    if {'uo','vo'}.issubset(result):
        result['current_speed'] = np.hypot(result.uo, result.vo)
    return result


def eligible_features(train):
    selected, audit = [], []
    for name in train.columns:
        if name in EXCLUDED or name.startswith('abundance_'):
            reason = 'identifier, quality flag, or target leakage'
        elif not pd.api.types.is_numeric_dtype(train[name]):
            reason = 'not numeric'
        else:
            x = train[name].replace([np.inf, -np.inf], np.nan)
            if x.notna().mean() < .8:
                reason = 'less than 80% finite coverage in earliest training window'
            elif x.nunique() < 3:
                reason = 'constant or near-constant in earliest training window'
            else:
                selected.append(name)
                reason = 'included'
        audit.append({'variable': name, 'reason': reason})
    return selected, audit


def forward_folds(frame):
    folds = []
    for start, end in [('2012-01-01','2014-01-01'), ('2014-01-01','2016-01-01'),
                       ('2016-01-01','2021-01-01')]:
        train = np.flatnonzero((frame.time < start).to_numpy())
        validation = np.flatnonzero(((frame.time >= start) & (frame.time < end)).to_numpy())
        if min(len(train), len(validation)) < 20:
            raise ValueError('Not enough data for forward validation windows')
        folds.append((train, validation))
    return folds


def fit_model(x, y, params, logged, trees, seed):
    model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                          RandomForestRegressor(**params, n_estimators=trees,
                                                random_state=seed, n_jobs=2))
    return model.fit(x, np.log1p(y) if logged else y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DATABASE)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/norwegian_ocean/forest_expanded')
    parser.add_argument('--configurations', type=int, default=48,
                        help='Forest configurations, each tested on raw and log1p abundance')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.configurations < 1:
        parser.error('configurations must be positive')
    if args.output.exists():
        parser.error('Choose a new output directory')
    with duckdb.connect(str(args.database), read_only=True) as con:
        raw = con.sql(f'SELECT * FROM norwegian_ocean WHERE {TARGET}>0 AND isfinite({TARGET}) ORDER BY time,row,col').df()
    frame = prepare_inputs(raw)
    development = frame[frame.time < '2021-01-01'].reset_index(drop=True)
    test = frame[frame.time >= '2021-01-01'].reset_index(drop=True)
    folds = forward_folds(development)
    features, audit = eligible_features(development.iloc[folds[0][0]])
    x = development[features].replace([np.inf,-np.inf],np.nan)
    y = development[TARGET].to_numpy()
    space = {'max_depth': [None, 3, 5, 8, 12], 'min_samples_leaf': [1, 2, 4, 8, 16],
             'max_features': [.33, .66, 1.0], 'max_samples': [.65, .85, None],
             'criterion': ['squared_error', 'poisson'], 'min_samples_split': [2, 6, 12]}
    parameters = list(ParameterSampler(space, n_iter=args.configurations, random_state=args.seed))
    trials, best = [], None
    print('Inputs:', features, flush=True)
    print('Forward folds:', [(len(t),len(v)) for t,v in folds], flush=True)
    for i, params in enumerate(parameters):
        for logged in [False, True]:
            scores, predictions = [], []
            for train_indices, valid_indices in folds:
                model = fit_model(x.iloc[train_indices], y[train_indices], params, logged, 250, args.seed)
                pred = original_predictions(model, x.iloc[valid_indices], logged)
                scores.append(float(r2_score(y[valid_indices], pred)))
                predictions.append(pred)
            trial = {'parameters': params, 'log_target': logged, 'fold_r2': scores,
                     'mean_fold_r2': float(np.mean(scores))}
            trials.append(trial)
            if best is None or trial['mean_fold_r2'] > best[0]['mean_fold_r2']:
                best = trial, predictions
        if (i+1) % 8 == 0 or i+1 == len(parameters):
            print(f'{2*(i+1)}/{2*len(parameters)} candidates; best mean forward R² {best[0]["mean_fold_r2"]:.3f}', flush=True)
    selection, cv_predictions = best
    # Selection is now frozen. More trees reduce Monte Carlo variation at refit.
    model = fit_model(x, y, selection['parameters'], selection['log_target'], 1000, args.seed)
    test_x = test[features].replace([np.inf,-np.inf],np.nan)
    pred = original_predictions(model, test_x, selection['log_target'])
    train_pred = original_predictions(model, x, selection['log_target'])
    baseline = np.full(len(test), y.mean())
    cv_rows = []
    for (_, indices), p in zip(folds, cv_predictions):
        subset = development.iloc[indices][['time','row','col',TARGET]].copy()
        subset['prediction'] = p
        cv_rows.append(subset)
    cv = pd.concat(cv_rows, ignore_index=True)
    report = {'features': features, 'feature_audit': audit, 'selection': selection,
              'candidate_count': len(trials), 'training_rows': len(development), 'test_rows': len(test),
              'test_months': int(test.time.nunique()), 'final_trees': 1000,
              'train': metrics(y, train_pred), 'test': metrics(test[TARGET], pred),
              'training_mean_baseline': metrics(test[TARGET], baseline),
              'test_r2_month_bootstrap_95ci': bootstrap_r2(test, pred, args.seed),
              'pooled_tuning_validation': metrics(cv[TARGET],cv.prediction),
              'scope': 'Forward CV selects mean raw-unit R²; 250 trees during search, 1000 at refit on all pre-2021 data. Validation scores are selection-biased. Test 2021 onward was previously inspected; exploratory, not fresh confirmation. Pixels may recur. Zero target is missing.',
              'preprocessing': 'Chlorophyll: unweighted mean of available depths <=10m; exclude deeper chlorophyll. Current speed=hypot(uo,vo). Season=sin/cos(2*pi*month/12). Eligibility determined on earliest training window. Fold-local median imputation.',
              'source_database': str(args.database.resolve()), 'seed': args.seed}
    args.output.mkdir(parents=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (args.output / 'search.json').write_text(json.dumps(trials, indent=2, allow_nan=False)+'\n')
    pd.DataFrame(audit).to_csv(args.output / 'feature_audit.csv',index=False)
    cv.to_csv(args.output / 'tuning_predictions.csv',index=False)
    predictions = test[['time','row','col',TARGET]].copy()
    predictions['prediction'], predictions['training_mean'] = pred, baseline
    predictions.to_csv(args.output / 'test_predictions.csv',index=False)
    joblib.dump({'model':model,'features':features,'log_target':selection['log_target'],
                 'preprocessing':report['preprocessing']},args.output / 'forest.joblib')
    # Diagnostic only, never used for selection. Shuffle sine/cosine together.
    groups = {'season (sin + cos)': ['month_sin','month_cos'],
              'currents (u, v, speed)': ['uo','vo','current_speed']}
    grouped = {name for values in groups.values() for name in values}
    groups.update({name:[name] for name in features if name not in grouped})
    rng = np.random.default_rng(args.seed)
    importance = []
    for name, columns in groups.items():
        columns = [c for c in columns if c in features]
        if not columns: continue
        drops = []
        for _ in range(20):
            permuted = test_x.copy()
            permuted[columns] = test_x[columns].iloc[rng.permutation(len(test_x))].to_numpy()
            drops.append(report['test']['r2']-r2_score(test[TARGET],original_predictions(model,permuted,selection['log_target'])))
        importance.append({'variable':name,'r2_drop':float(np.mean(drops)),'shuffle_std':float(np.std(drops))})
    importance = pd.DataFrame(importance).sort_values('r2_drop')
    importance.to_csv(args.output / 'test_permutation_importance.csv',index=False)
    visualize(report, predictions, cv, importance, args.output)
    print(json.dumps({k:report[k] for k in ['selection','train','test','training_mean_baseline','test_r2_month_bootstrap_95ci']},indent=2),flush=True)
    print('Saved to',args.output,flush=True)


def visualize(report, test, cv, importance, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, teal, coral, gray = '#193642','#087f8c','#c95d50','#dce5e8'
    plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':gray})
    fig, axes = plt.subplots(2,2,figsize=(15,12),layout='constrained')
    fig.suptitle(f'Random forest · environmental inputs + seasonality\n'
                 f'{len(report["features"])} inputs · {report["candidate_count"]} candidates · 3 forward validation windows · 1,000 final trees',
                 fontsize=18,weight='bold')
    ax=axes[0,0]
    lim=max(test[TARGET].max(),test.prediction.max())*1.06
    for year,marker in [(2021,'o'),(2022,'^')]:
        subset=test[test.time.dt.year==year]
        ax.scatter(subset[TARGET],subset.prediction,s=42,alpha=.7,marker=marker,label=str(year))
    ax.plot([0,lim],[0,lim],'--',color='gray',label='Perfect prediction')
    ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Observed abundance',ylabel='Predicted abundance',
           title=f'Temporal test · R² {report["test"]["r2"]:.3f} · r {report["test"]["pearson_r"]:.3f}')
    ax.legend(frameon=False)
    lo,hi=report['test_r2_month_bootstrap_95ci']
    ax.text(.04,.96,f'{len(test)} records / {report["test_months"]} months\nMonth-bootstrap R² interval: [{lo:.2f}, {hi:.2f}]',
            transform=ax.transAxes,va='top',fontsize=10)
    ax=axes[0,1]
    vals=report['selection']['fold_r2']+[report['test']['r2'],report['training_mean_baseline']['r2']]
    labels=['CV: 2012–13','CV: 2014–15','CV: 2016–20','Test: 2021–22','Test: mean baseline']
    ax.barh(labels,vals,color=[teal]*3+[coral,'#899ba3'])
    for i,v in enumerate(vals): ax.text(v+(.015 if v>=0 else -.015),i,f'{v:.3f}',ha='left' if v>=0 else 'right',va='center')
    ax.axvline(0,color=ink,lw=.8)
    ax.set(xlabel='R² in original abundance units',title='Forward validation and later test')
    ax.set_xlim(min(0,min(vals))-.2,max(0,max(vals))+.2)
    ax.invert_yaxis()
    ax=axes[1,0]
    monthly=test.groupby('time').agg(observed=(TARGET,'mean'),predicted=('prediction','mean'),n=(TARGET,'size'))
    positions=np.arange(len(monthly))
    ax.plot(positions,monthly.observed,'o-',color=teal,label='Observed mean')
    ax.plot(positions,monthly.predicted,'s--',color=coral,label='Predicted mean')
    ax.set(xticks=positions,xticklabels=[f'{t:%Y-%m}\nn={n}' for t,n in zip(monthly.index,monthly.n)],
           ylabel='Mean abundance at sampled pixels',title='Test months · gaps compressed; coverage varies')
    ax.tick_params(axis='x',labelsize=8)
    ax.legend(frameon=False)
    ax=axes[1,1]
    ax.barh(importance.variable,importance.r2_drop,xerr=importance.shuffle_std,color=teal,alpha=.85)
    ax.axvline(0,color=ink,lw=.8)
    ax.set(xlabel='Test R² loss after shuffling (mean ± shuffle SD)',title='What the fitted model uses on the test sample')
    ax.tick_params(axis='y',labelsize=10)
    fig.get_layout_engine().set(rect=(0,.065,1,.935),h_pad=.18,w_pad=.18)
    fig.text(.04,.035,'Validation tuned the model; its scores are optimistic. Test has been inspected in earlier experiments. No causal effects inferred.',fontsize=10)
    fig.text(.04,.016,'Permutation importance is diagnostic, not a selection step; correlated inputs can hide importance. Zero abundance excluded throughout.',fontsize=10)
    for ext in ['png','pdf']:
        fig.savefig(output / f'forest_results.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
