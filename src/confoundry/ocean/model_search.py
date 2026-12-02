"""Nested, blocked regression selection for positive daily plankton abundance.

Optional dependencies: catboost and xgboost. Output directories must be new.
Raw squared error is the primary objective; log1p squared error is secondary.
This estimates the performance of a selection procedure, not an absolute optimum.
"""

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, TweedieRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from confoundry.ocean.data import load_dataframe
from confoundry.ocean.features import prepare_inputs
from confoundry.ocean.overview import ENVIRONMENT, SEASON, TARGET, _scores, validation_splits

DAY_FEATURES = [f"day_{kind}{k}" for k in (1, 2, 3) for kind in ("sin", "cos")]


def prediction_inputs(frame):
    """Return environmental and seasonal features; never target/location/year.

    Original monthly cyclic features are retained. Three day-of-year harmonics
    add a smooth within-month representation, using fractional calendar years.
    """
    result = prepare_inputs(frame)
    days = np.where(frame.time.dt.is_leap_year, 366., 365.)
    phase = (frame.time.dt.dayofyear.to_numpy() - 1) / days
    for k in (1, 2, 3):
        result[f"day_sin{k}"] = np.sin(2*np.pi*k*phase)
        result[f"day_cos{k}"] = np.cos(2*np.pi*k*phase)
    return result[ENVIRONMENT + SEASON + DAY_FEATURES].replace([np.inf, -np.inf], np.nan)


def candidate_configurations():
    """Return the fixed 83 configurations (families, targets, penalties)."""
    items = []
    def add(family, target, **params):
        items.append(dict(id=f"c{len(items):03d}", family=family, target=target, params=params))
    for target in ["raw", "log"]:
        for alpha in [.1, 10., 100.]: add("Ridge", target, alpha=alpha)
        for knots in [3,5]:
            for alpha in [1.,100.]: add("Spline ridge",target,n_knots=knots,alpha=alpha)
        for c in [1.,10.]:
            for gamma in [.05,.2]: add("RBF SVR",target,C=c,gamma=gamma)
        for alpha in [.1,1.]:
            for gamma in [.03,.1]: add("RBF kernel ridge",target,alpha=alpha,gamma=gamma)
        for leaf in [2,8]:
            for features in [.7,1.]: add("Extra trees",target,min_samples_leaf=leaf,max_features=features)
        for leaf in [2,8]: add("Random forest",target,min_samples_leaf=leaf,max_features=.7)
        for leaves in [7,15]:
            for penalty in [1.,20.]: add("Histogram boosting",target,max_leaf_nodes=leaves,l2_regularization=penalty)
        for depth in [3,5]:
            for penalty in [3.,20.]: add("CatBoost",target,depth=depth,l2_leaf_reg=penalty)
        for depth in [2,4]:
            for child in [10.,30.]: add("XGBoost",target,max_depth=depth,min_child_weight=child)
        for alpha in [.1,10.]: add("Seasonal harmonics",target,alpha=alpha)
    for power in [1.2,1.5,1.8]:
        for depth in [2,4]: add("XGBoost Tweedie","raw",max_depth=depth,tweedie_variance_power=power)
    for power in [1.5,2.]:
        for alpha in [.1,1.]: add("Spline Tweedie","raw",power=power,alpha=alpha)
    add("Original forest", "raw")
    add("Original season forest", "raw")
    add("Original season forest", "log")
    return items


class AbundanceRegressor(RegressorMixin, BaseEstimator):
    """Training-only preprocessing with an explicit target scale and inversion."""
    def __init__(self, config):
        self.config = config

    def fit(self, X, y):
        cfg, p = self.config, self.config["params"]
        family = cfg["family"]
        wanted = (DAY_FEATURES if family == "Seasonal harmonics" else
                  ENVIRONMENT + SEASON if family == "Original forest" else
                  SEASON if family == "Original season forest" else list(X.columns))
        # Training-only coverage/variation rules; no target-driven feature filter.
        self.columns_ = [c for c in wanted if X[c].notna().mean() >= .8 and X[c].nunique() >= 3]
        if not self.columns_: raise ValueError("No eligible training features")
        parts = [SimpleImputer(strategy="median")]
        if family in ["Spline ridge", "Spline Tweedie"]:
            parts.append(SplineTransformer(n_knots=p.get("n_knots",3),degree=3,include_bias=False,extrapolation="linear"))
        parts.append(StandardScaler())
        if family in ["Original forest", "Original season forest"]:
            estimator = RandomForestRegressor(n_estimators=160,min_samples_leaf=5,max_features=.8,random_state=19,n_jobs=1)
        elif family in ["Ridge", "Spline ridge", "Seasonal harmonics"]:
            estimator = Ridge(alpha=p["alpha"])
        elif family == "RBF SVR":
            estimator = SVR(kernel="rbf",epsilon=.1,**p)
        elif family == "RBF kernel ridge":
            estimator = KernelRidge(kernel="rbf",**p)
        elif family in ["Random forest", "Extra trees"]:
            cls = RandomForestRegressor if family == "Random forest" else ExtraTreesRegressor
            estimator = cls(n_estimators=180,random_state=2026,n_jobs=1,**p)
        elif family == "Histogram boosting":
            estimator = HistGradientBoostingRegressor(max_iter=250,learning_rate=.04,min_samples_leaf=15,
                                                      early_stopping=False,random_state=2026,**p)
        elif family == "CatBoost":
            from catboost import CatBoostRegressor
            estimator = CatBoostRegressor(iterations=350,learning_rate=.035,loss_function="RMSE",
                                          thread_count=1,random_seed=2026,verbose=False,allow_writing_files=False,**p)
        elif family in ["XGBoost", "XGBoost Tweedie"]:
            from xgboost import XGBRegressor
            estimator = XGBRegressor(n_estimators=350,learning_rate=.035,reg_lambda=10.,subsample=.85,
                                     colsample_bytree=.85,tree_method="hist",n_jobs=1,random_state=2026,
                                     objective="reg:tweedie" if family.endswith("Tweedie") else "reg:squarederror",**p)
        elif family == "Spline Tweedie":
            estimator = TweedieRegressor(link="log",max_iter=1000,tol=1e-6,**p)
        else: raise ValueError(f"Unknown family: {family}")
        self.model_ = make_pipeline(*parts,estimator)
        y = np.asarray(y,float)
        self.log_ = cfg["target"] == "log"
        target = np.log1p(y) if self.log_ else y
        if family.startswith("Original"):
            self.center_,self.scale_=0.,1.
        elif family.endswith("Tweedie"):
            self.center_,self.scale_=0.,float(y.mean())
        else:
            self.center_,self.scale_=float(target.mean()),max(float(target.std()),1e-12)
        self.model_.fit(X[self.columns_],(target-self.center_)/self.scale_)
        return self

    def predict(self, X):
        p = self.model_.predict(X[self.columns_])*self.scale_+self.center_
        if self.log_: p=np.expm1(p)
        p=np.maximum(0,p)
        if not np.isfinite(p).all(): raise ValueError("Nonfinite predictions")
        return p


class SelectedEnsemble(RegressorMixin, BaseEstimator):
    """Refittable selection of one model or an equal-weight diverse ensemble."""
    def __init__(self, configs, objective="raw"):
        self.configs=configs
        self.objective=objective

    def fit(self,X,y):
        self.models_=[AbundanceRegressor(c).fit(X,y) for c in self.configs]
        return self

    def predict(self,X):
        predictions=np.array([m.predict(X) for m in self.models_])
        return (np.expm1(np.log1p(predictions).mean(axis=0)) if self.objective=="log"
                else predictions.mean(axis=0))


def inner_splits(frame, scheme, seed=18):
    """Split outer training rows only, preserving month, space or time blocks."""
    if scheme == "Later years":
        months=np.array(sorted(frame.time.dt.to_period("M").unique()))
        boundaries=[int(len(months)*v) for v in [.4,.6,.8,1.]]
        periods=frame.time.dt.to_period("M").to_numpy()
        splits=[]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            train=np.flatnonzero(periods < months[a])
            test=np.flatnonzero(np.isin(periods,months[a:b]))
            if min(len(train),len(test))<10: raise ValueError("Inner time block too small")
            splits.append((train,test))
        return splits
    groups = (np.floor(frame.x).astype(int).astype(str)+":"+np.floor(frame.y).astype(int).astype(str)
              if scheme=="Held-out locations" else frame.time.dt.to_period("M").astype(str))
    return list(GroupKFold(3,shuffle=True,random_state=seed).split(frame,groups=groups))


def _trial(config,X,y,splits):
    start=time.monotonic()
    prediction=np.full(len(y),np.nan)
    try:
        with threadpool_limits(limits=1):
            for train,test in splits:
                model=AbundanceRegressor(config).fit(X.iloc[train],y[train])
                prediction[test]=model.predict(X.iloc[test])
        valid=np.isfinite(prediction)
        raw=float(np.mean((y[valid]-prediction[valid])**2))
        log=float(np.mean((np.log1p(y[valid])-np.log1p(prediction[valid]))**2))
        if not np.isfinite(raw+log): raise ValueError("Nonfinite validation loss")
        return dict(id=config["id"],family=config["family"],target=config["target"],raw_mse=raw,log_mse=log,
                    seconds=time.monotonic()-start,error=None),prediction
    except (ValueError,RuntimeError,FloatingPointError) as error:
        return dict(id=config["id"],family=config["family"],target=config["target"],raw_mse=float("inf"),
                    log_mse=float("inf"),seconds=time.monotonic()-start,error=str(error)),prediction


def search_training(frame,X,y,scheme,configs,*,workers=4):
    """Tune using only supplied training rows; return selections and full audit."""
    splits=inner_splits(frame,scheme)
    with joblib.parallel_config(backend="loky",inner_max_num_threads=1):
        results=joblib.Parallel(n_jobs=workers)(joblib.delayed(_trial)(cfg,X,y,splits) for cfg in configs)
    table=pd.DataFrame([r[0] for r in results])
    pred={r[0]["id"]:r[1] for r in results}
    lookup={cfg["id"]:cfg for cfg in configs}
    good=table[table.error.isna()].copy()
    if good.empty: raise ValueError("Every regression trial failed")
    selections={}
    for objective in ["raw","log"]:
        loss=objective+"_mse"
        ranking=good.sort_values([loss,"id"])
        best=ranking.iloc[0]
        # At most one member per family; all choices stay inside inner CV.
        diverse=ranking.drop_duplicates("family").head(3).id.tolist()
        stacked=np.array([pred[k] for k in diverse])
        p=(np.expm1(np.log1p(stacked).mean(axis=0)) if objective=="log" else stacked.mean(axis=0))
        valid=np.isfinite(p)
        ensemble_loss=float(np.mean(((np.log1p(y[valid])-np.log1p(p[valid])) if objective=="log" else (y[valid]-p[valid]))**2))
        ids=diverse if ensemble_loss<float(best[loss]) else [best.id]
        selections[objective]=dict(configs=[lookup[k] for k in ids],
                                   label=" + ".join(lookup[k]["family"]+"/"+lookup[k]["target"] for k in ids),
                                   inner_loss=min(ensemble_loss,float(best[loss])))
    return selections,table,pred


def _fit_prediction(configs,objective,X,y,train,test):
    with threadpool_limits(limits=1):
        model=SelectedEnsemble(configs,objective).fit(X.iloc[train],y[train])
        p=model.predict(X.iloc[test])
    return model,p


def run_regression_search(database, output, *, workers=4):
    """Run nested blocked model selection, write audited scores and fitted models.

    Five month-block folds, five unbuffered spatial folds and three forward
    windows form independent outer evaluations. Inner tuning uses three folds
    of the same block type. Previously inspected data remain exploratory.
    Save primary raw-MSE and secondary log-MSE selections refitted on all rows.
    """
    from confoundry.ocean.overview import _model
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    frame=load_dataframe(database).sort_values(["time","row","col"]).reset_index(drop=True)
    if frame.duplicated(["time","row","col"]).any(): raise ValueError("Duplicate date/pixel keys")
    X=prediction_inputs(frame)
    y=frame[TARGET].to_numpy()
    configs=candidate_configurations()
    (output/"candidates.json").write_text(json.dumps(configs,indent=2)+"\n")
    outer=[s for s in validation_splits(frame) if s[0]!="Held-out months" or s[1]==42]
    all_predictions,all_trials,selections,split_rows,learning=[],[],[],[],[]
    for number,(scheme,repeat,fold,train,test) in enumerate(outer,1):
        started=time.monotonic()
        print(f"Starting nested search {number}/{len(outer)}: {scheme}, fold {fold}, train={len(train)}, test={len(test)}",flush=True)
        selected,trials,inner_predictions=search_training(frame.iloc[train].reset_index(drop=True),X.iloc[train].reset_index(drop=True),y[train],scheme,configs,workers=workers)
        trials["scheme"],trials["fold"]=scheme,fold
        all_trials.append(trials)
        split_rows.extend(dict(scheme=scheme,fold=fold,role=role,row_index=int(i)) for role,indices in [("train",train),("test",test)] for i in indices)
        for objective in ["raw","log"]:
            choice=selected[objective]
            selections.append(dict(scheme=scheme,fold=fold,objective=objective,**choice))
            model,p=_fit_prediction(choice["configs"],objective,X,y,train,test)
            all_predictions.extend(dict(scheme=scheme,fold=fold,method="Selected "+objective,objective=objective,row_index=int(i),observed=float(y[i]),predicted=float(v)) for i,v in zip(test,p))
            # Family-specific nested tuning helps distinguish model capacity.
            for family,rows in trials[trials.error.isna()].groupby("family"):
                best=rows.sort_values([objective+"_mse","id"]).iloc[0].id
                cfg=next(c for c in configs if c["id"]==best)
                _,p_family=_fit_prediction([cfg],objective,X,y,train,test)
                all_predictions.extend(dict(scheme=scheme,fold=fold,method=family,objective=objective,row_index=int(i),observed=float(y[i]),predicted=float(v)) for i,v in zip(test,p_family))
            if scheme=="Held-out months" and objective=="raw":
                periods=frame.iloc[train].time.dt.to_period("M").to_numpy()
                groups=np.unique(periods)
                rng=np.random.default_rng(77+fold);rng.shuffle(groups)
                for fraction in [.25,.5,.75,1.]:
                    chosen=groups[:max(5,int(len(groups)*fraction))]
                    small=train[np.isin(periods,chosen)]
                    _,lp=_fit_prediction(choice["configs"],objective,X,y,small,test)
                    learning.append(dict(fold=fold,fraction=fraction,train_rows=len(small),train_months=len(chosen),**_scores(y[test],lp)))
        # Baselines are prespecified and use original monthly cyclic features.
        baselines={"Training mean":np.full(len(test),y[train].mean())}
        for label,modelname,cols in [("Original forest","Environment + season",ENVIRONMENT+SEASON),
                                     ("Original forest log","Environment + season (log)",ENVIRONMENT+SEASON),
                                     ("Season forest","Season only",SEASON),
                                     ("Season forest log","Season only (log)",SEASON)]:
            model=_model(modelname).fit(X.iloc[train][cols],y[train])
            baselines[label]=np.maximum(0,model.predict(X.iloc[test][cols]))
        for label,p in baselines.items():
            all_predictions.extend(dict(scheme=scheme,fold=fold,method=label,objective="baseline",row_index=int(i),observed=float(y[i]),predicted=float(v)) for i,v in zip(test,p))
        pd.DataFrame(all_predictions).to_csv(output/"outer_predictions.csv",index=False)
        pd.concat(all_trials).to_csv(output/"inner_trials.csv",index=False)
        pd.DataFrame(split_rows).to_csv(output/"outer_split_membership.csv",index=False)
        (output/"outer_selections.json").write_text(json.dumps(selections,indent=2)+"\n")
        print(f"Completed {scheme} fold {fold} in {time.monotonic()-started:.1f}s; raw selection: {selected['raw']['label']}",flush=True)
    predictions=pd.DataFrame(all_predictions)
    scores=[]
    for (scheme,method,objective),g in predictions.groupby(["scheme","method","objective"]):
        scores.append(dict(scheme=scheme,method=method,objective=objective,n=len(g),**_scores(g.observed,g.predicted)))
    pd.DataFrame(scores).to_csv(output/"scores.csv",index=False)
    pd.DataFrame(learning).to_csv(output/"learning_curves.csv",index=False)
    fold_scores=[]
    for (scheme,fold,method,objective),g in predictions.groupby(["scheme","fold","method","objective"]):
        fold_scores.append(dict(scheme=scheme,fold=int(fold),method=method,objective=objective,n=len(g),**_scores(g.observed,g.predicted)))
    pd.DataFrame(fold_scores).to_csv(output/"fold_scores.csv",index=False)
    print("Selecting final models from all-data inner month-block validation",flush=True)
    selected,trials,_=search_training(frame,X,y,"Held-out months",configs,workers=workers)
    trials.to_csv(output/"final_training_trials.csv",index=False)
    for objective,choice in selected.items():
        with threadpool_limits(limits=1):
            model=SelectedEnsemble(choice["configs"],objective).fit(X,y)
        joblib.dump(model,output/f"selected_{objective}_model.joblib")
    summary=dict(database=str(database),rows=len(frame),dates=int(frame.time.nunique()),months=int(frame.time.dt.to_period("M").nunique()),
                 candidate_count=len(configs),families=sorted({c["family"] for c in configs}),features=list(X),
                 final_selections=selected,outer_scores=scores,
                 objective="Primary: minimize raw-abundance MSE. Secondary: minimize log1p-abundance MSE. No test-based selection.",
                 method="Nested validation: 5 month-grouped folds; 5 unbuffered 1-degree spatial folds; 3 expanding-time evaluations. Every search uses three inner folds with the corresponding blocking. Equal-weight ensembles of the best three distinct inner-CV families are compared with the best single model within inner CV. Final all-data models are chosen using month-block inner CV; outer scores describe the selection procedure, not an independently tested final fit.",
                 limits="Positive observations only; no absence prediction or advance forecast. Calendar-date matching, not simultaneous sampling. Model selection and previous reports used this dataset: exploratory, not fresh external validation. Spatial folds have no buffer and can share dates. Row-weighted metrics give heavily sampled dates more weight.",
                 sources=["https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html",
                          "https://catboost.ai/docs/en/concepts/loss-functions-regression",
                          "https://xgboost.readthedocs.io/en/stable/parameter.html"])
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
