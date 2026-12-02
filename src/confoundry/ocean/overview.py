"""Describe daily matched ocean data and benchmark abundance prediction.

All models are prespecified. Learned feature selection, imputation and scaling
use training rows only. Outputs are local scientific artifacts, not package data.
PDF rendering requires the optional ``reportlab`` package.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from confoundry.ocean.data import load_dataframe
from confoundry.ocean.features import eligible_features, prepare_inputs

TARGET = "plankton_abundance"
ENVIRONMENT = ["spar", "mlotst", "thetao", "so", "chl_mean_le10m", "tcc", "tp", "bottomT", "uo", "vo"]
SEASON = ["month_sin", "month_cos"]
MODELS = ["Training mean", "Season only", "Season only (log)", "Environment only", "Environment + season", "Environment + season (log)", "Ridge + season (log)"]
LABELS = {
    "spar": "Estimated PAR (W/m2)", "mlotst": "Mixed-layer thickness (m)",
    "thetao": "Shallow potential temperature (C)", "so": "Shallow practical salinity",
    "chl_mean_le10m": "Shallow chlorophyll-a (mg/m3)", "tcc": "Cloud-cover fraction",
    "tp": "Precipitation (mm / source interval)", "bottomT": "Bottom potential temperature (C)",
    "uo": "Eastward current (m/s)", "vo": "Northward current (m/s)",
    "month_sin": "Season: sine", "month_cos": "Season: cosine",
}


def validation_splits(frame):
    """Return positional train/test arrays with explicitly blocked validation.

    Month folds keep year-month groups together (including adjacent dates).
    Forward windows contain no training dates at or after their test boundary.
    Spatial folds hold out 1-degree cells; they are unbuffered and may share dates.
    """
    month = frame.time.dt.to_period("M").astype(str)
    spatial = np.floor(frame.x).astype(int).astype(str) + ":" + np.floor(frame.y).astype(int).astype(str)
    splits = []
    for seed in [42, 43, 44]:
        for fold, (train, test) in enumerate(GroupKFold(5, shuffle=True, random_state=seed).split(frame, groups=month)):
            splits.append(("Held-out months", seed, fold, train, test))
    for fold, (start, end) in enumerate([("2012-01-01", "2014-01-01"), ("2014-01-01", "2021-01-01"), ("2021-01-01", "2023-01-01")]):
        train = np.flatnonzero((frame.time < start).to_numpy())
        test = np.flatnonzero(((frame.time >= start) & (frame.time < end)).to_numpy())
        if min(len(train), len(test)) < 20:
            raise ValueError(f"Insufficient observations for forward window {start}..{end}")
        splits.append(("Later years", 0, fold, train, test))
    for fold, (train, test) in enumerate(GroupKFold(5).split(frame, groups=spatial)):
        splits.append(("Held-out locations", 0, fold, train, test))
    return splits


def _model(name):
    if name == "Training mean":
        return DummyRegressor(strategy="mean")
    estimator = (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
                 if name.startswith("Ridge") else
                 make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
                     n_estimators=160, min_samples_leaf=5, max_features=0.8,
                     random_state=19, n_jobs=2)))
    if "(log)" in name:
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return estimator


def _scores(y, p):
    return dict(r2=float(r2_score(y, p)), log1p_r2=float(r2_score(np.log1p(y), np.log1p(p))),
                mae=float(mean_absolute_error(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))))


def _interval(y, p, groups, seed=25):
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    scores = []
    for _ in range(600):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if np.ptp(y[idx]):
            scores.append(r2_score(y[idx], p[idx]))
    return np.quantile(scores, [.025, .975]).tolist()


def create_overview(database, output, *, pdf=None):
    """Write plots, CSV diagnostics, predictions, JSON summary and optional PDF.

    ``database`` is a daily, positive-abundance Norwegian Ocean measurement DB.
    ``output`` must be a new directory. ``pdf`` is an optional new PDF path;
    reportlab is required only when rendering that file. Return the summary dict.
    Evaluation is exploratory, without hyperparameter tuning or model selection.
    Target components, coordinates and year are never supplied as predictors.
    """
    import duckdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if pdf is not None and Path(pdf).exists():
        raise FileExistsError(pdf)
    frame = load_dataframe(database).sort_values(["time", "row", "col"]).reset_index(drop=True)
    with duckdb.connect(str(database), read_only=True) as con:
        settings = json.loads(con.execute("SELECT settings FROM gather_metadata").fetchone()[0])
    if settings["temporal_resolution"] != "daily":
        raise ValueError("This report requires daily matched data")
    if frame.duplicated(["time", "row", "col"]).any():
        raise ValueError("Duplicate date/pixel keys")
    output.mkdir(parents=True)
    prepared = prepare_inputs(frame)
    # uo and vo have different vertical support. Do not combine into speed.
    prepared = prepared.drop(columns="current_speed", errors="ignore")
    y = frame[TARGET].to_numpy()
    coverage = pd.DataFrame([dict(variable=c, available=int(frame[c].notna().sum()),
                                 missing=int(frame[c].isna().sum()), distinct=int(frame[c].nunique())) for c in frame])
    coverage.to_csv(output/"column_coverage.csv", index=False)
    frame.describe(include="all").to_csv(output/"descriptive_statistics.csv")
    predictions, folds, audits, importance = [], [], [], []
    for scheme, repeat, fold, train, test in validation_splits(frame):
        selected, audit = eligible_features(prepared.iloc[train])
        environmental = [c for c in ENVIRONMENT if c in selected]
        for record in audit:
            audits.append(dict(scheme=scheme, repeat=repeat, fold=fold, **record))
        for name in MODELS:
            columns = SEASON if name.startswith("Season only") else environmental if name == "Environment only" else environmental + SEASON
            if name == "Training mean":
                columns = SEASON
            model = _model(name)
            model.fit(prepared.iloc[train][columns], y[train])
            p = np.maximum(0, model.predict(prepared.iloc[test][columns]))
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite predictions")
            folds.append(dict(scheme=scheme, repeat=repeat, fold=fold, model=name,
                              train_n=len(train), test_n=len(test), train_end=str(frame.time.iloc[train].max().date()),
                              test_start=str(frame.time.iloc[test].min().date()), test_end=str(frame.time.iloc[test].max().date()),
                              features=", ".join(columns), **_scores(y[test], p)))
            predictions.extend(dict(scheme=scheme, repeat=repeat, fold=fold, model=name, row_index=int(i),
                                    time=str(frame.time.iloc[i].date()), observed=float(y[i]), predicted=float(pred))
                               for i, pred in zip(test, p))
            if scheme == "Held-out months" and repeat == 42 and name == "Environment + season":
                imp = permutation_importance(model, prepared.iloc[test][columns], y[test], scoring="r2",
                                             n_repeats=12, random_state=11, n_jobs=1)
                importance.extend(dict(fold=fold, variable=c, r2_drop=float(v)) for c, v in zip(columns, imp.importances_mean))
        print(f"Completed {scheme}: repeat {repeat}, fold {fold}", flush=True)
    pred = pd.DataFrame(predictions)
    pd.DataFrame(folds).to_csv(output/"fold_scores.csv", index=False)
    pd.DataFrame(audits).to_csv(output/"training_feature_audit.csv", index=False)
    pred.to_csv(output/"held_out_predictions.csv", index=False)
    imp = pd.DataFrame(importance)
    imp.to_csv(output/"permutation_importance.csv", index=False)
    scores = []
    for (scheme, repeat, name), group in pred.groupby(["scheme", "repeat", "model"], sort=False):
        scores.append(dict(scheme=scheme, repeat=int(repeat), model=name, n=len(group), **_scores(group.observed, group.predicted)))
    scores = pd.DataFrame(scores)
    scores.to_csv(output/"pooled_scores.csv", index=False)
    grouped = scores.groupby(["scheme", "model"])[["r2", "log1p_r2", "mae", "rmse"]].mean().reset_index()
    grouped.to_csv(output/"model_comparison.csv", index=False)
    association = []
    for c in ENVIRONMENT:
        if c in prepared:
            mask = prepared[c].notna()
            association.append(dict(variable=c, spearman=float(spearmanr(prepared.loc[mask, c], y[mask]).statistic), n=int(mask.sum())))
    association = pd.DataFrame(association).sort_values("spearman")
    association.to_csv(output/"target_associations.csv", index=False)
    primary = pred[(pred.scheme == "Held-out months") & (pred.repeat == 42) & (pred.model == "Environment + season")].sort_values("row_index")
    late = pred[(pred.scheme == "Later years") & (pred.fold == 2) & (pred.model == "Environment + season")].sort_values("row_index")
    summary = dict(database=str(database), rows=len(frame), columns=len(frame.columns), dates=int(frame.time.nunique()),
                   year_months=int(frame.time.dt.to_period("M").nunique()), pixels=len(frame[["row", "col"]].drop_duplicates()),
                   start=str(frame.time.min().date()), end=str(frame.time.max().date()),
                   abundance_quantiles={str(k):float(v) for k,v in frame[TARGET].quantile([0,.25,.5,.75,.9,.95,1]).items()},
                   mean_abundance=float(y.mean()), top_ten_percent_abundance_share=float(np.sort(y)[-int(np.ceil(len(y)*.1)):].sum()/y.sum()),
                   comparison=grouped.to_dict("records"),
                   primary_grouped_r2_interval=_interval(primary.observed.to_numpy(), primary.predicted.to_numpy(), pd.to_datetime(primary.time).dt.to_period("M").astype(str).to_numpy()),
                   last_window=dict(n=len(late), **_scores(late.observed, late.predicted)),
                   last_window_r2_interval=_interval(late.observed.to_numpy(), late.predicted.to_numpy(), pd.to_datetime(late.time).dt.to_period("M").astype(str).to_numpy()),
                   model_specifications="Random forests: 160 trees, min_samples_leaf=5, max_features=0.8, seed=19. Ridge: training-median imputation, training standardization, alpha=10. Log models fit log1p(abundance) and invert with expm1, without smearing correction; these do not estimate the raw conditional mean. Each observation row has equal weight. No model is tuned or selected on evaluation data.",
                   method="Prespecified models; train-only >=80% coverage and >=3 unique-value eligibility; no tuning. Month-block CV: 3 repeats x 5 folds. Forward windows: 2012-2013, 2014-2020, 2021-2022. Spatial CV: five unbuffered 1-degree block folds. Scores pooled over held-out rows, then averaged across repeats. Intervals bootstrap held-out month blocks, conditional on fitted predictions; not full training uncertainty.",
                   excluded="Target and trophic components; identifiers/coordinates/year; sparse satellite and ice fields. No derived current speed because current components have unequal depth support.",
                   interpretation="Prediction of positive-abundance observations given same-day environmental fields. Not occurrence prediction, unconditional ocean abundance, advance forecasting, or causal attribution.")
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "figure.facecolor":"white", "axes.labelcolor":"#243b4a"})
    teal, orange, ink = "#087f8c", "#d17b3a", "#243b4a"
    figures = []
    def save(fig, name):
        path = output/(name+".png")
        fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        figures.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    m = axes[0,0].scatter(frame.x, frame.y, c=np.log10(y), cmap="viridis", s=24, alpha=.75)
    axes[0,0].set(xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)", title="Observation locations (not area-wide coverage)")
    axes[0,0].set_aspect(1/np.cos(np.deg2rad(frame.y.mean())))
    fig.colorbar(m, ax=axes[0,0], label="log10 abundance (individuals/m3)")
    years = frame.groupby(frame.time.dt.year).size().reindex(range(2009,2023), fill_value=0)
    axes[0,1].bar(years.index, years.values, color=teal)
    axes[0,1].set(title="Uneven sampling over time", ylabel="Retained rows", xlabel="Year", xticks=[2009,2012,2015,2018,2021])
    axes[1,0].scatter(frame.time, frame.y, s=12, c=teal, alpha=.6)
    axes[1,0].set(title="Sampling dates and latitude", xlabel="Date", ylabel="Latitude (degrees north)")
    cov = coverage[~coverage.variable.isin(["time","year","month","row","col","x","y","month_sin","month_cos"])].copy()
    cov["fraction"] = cov.available/len(frame)
    counts = [int((cov.fraction==1).sum()), int(((cov.fraction>=.8)&(cov.fraction<1)).sum()), int(((cov.fraction>0)&(cov.fraction<.8)).sum()), int((cov.fraction==0).sum())]
    axes[1,1].barh(["Complete", "80-99%", "Below 80%", "Entirely missing"], counts, color=[teal,teal,orange,"#99a5ad"])
    axes[1,1].set(title="Coverage of 48 measurement columns", xlabel="Number of columns")
    for i, n in enumerate(counts): axes[1,1].text(n+.2,i,str(n),va="center")
    axes[1,1].set_xlim(0,max(counts)+4)
    save(fig,"01_sampling_and_coverage")

    fig, axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    axes[0,0].hist(y,bins=35,color=teal)
    axes[0,0].set(title="A strongly skewed response",xlabel="Abundance (individuals/m3)",ylabel="Rows")
    axes[0,1].hist(np.log10(y),bins=24,color=teal)
    axes[0,1].set(title="The same response on a log scale",xlabel="log10 abundance",ylabel="Rows")
    months = range(1,13)
    axes[1,0].boxplot([y[frame.month==m] for m in months], tick_labels=list(months), showfliers=False)
    axes[1,0].set(yscale="log",title="Seasonality, with unequal sampling",xlabel="Month (January = 1)",ylabel="Abundance (individuals/m3; log axis)")
    axes[1,1].bar(list(months), frame.groupby("month").size().reindex(months, fill_value=0), color=orange)
    axes[1,1].set(title="Rows behind the seasonal comparison",xlabel="Month",ylabel="Rows",xticks=list(months))
    save(fig,"02_abundance_and_seasonality")

    fig, axes = plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for ax,c in zip(axes.flat,["spar","thetao","so","mlotst","chl_mean_le10m","bottomT"]):
        scatter = ax.scatter(prepared[c],y,s=17,c=frame.month,cmap="twilight",vmin=1,vmax=12,alpha=.6)
        rho = float(association.loc[association.variable==c,"spearman"].iloc[0])
        ax.set(yscale="log",xlabel=LABELS[c],ylabel="Abundance (log axis)",title=f"Spearman rho = {rho:+.2f}")
    fig.colorbar(scatter, ax=axes.ravel().tolist(), label="Calendar month", ticks=[1,3,6,9,12], shrink=.8, pad=.02)
    save(fig,"03_environment_relationships")

    fig, axes = plt.subplots(1,2,figsize=(12,7),gridspec_kw={"width_ratios":[1.45,1]},constrained_layout=True)
    short=["PAR","Mixed layer","Temp.","Salinity","Chl-a","Cloud","Precip.","Bottom T","East u","North v"]
    corr=prepared[ENVIRONMENT].corr(method="spearman")
    im=axes[0].imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    axes[0].set(xticks=range(10),yticks=range(10),xticklabels=short,yticklabels=short,title="Predictors share information")
    plt.setp(axes[0].get_xticklabels(),rotation=60,ha="right")
    fig.colorbar(im,ax=axes[0],shrink=.65,label="Spearman correlation")
    axes[1].barh(association.variable, association.spearman,color=[teal if v>=0 else orange for v in association.spearman])
    axes[1].axvline(0,color=ink,lw=.6)
    axes[1].set(xlim=(-1,1),xlabel="Spearman correlation with abundance",title="Association is not predictive validation")
    save(fig,"04_correlations")

    fig,axes=plt.subplots(1,3,figsize=(13,6),sharey=True,sharex=True,constrained_layout=True)
    for ax,scheme in zip(axes,["Held-out months","Later years","Held-out locations"]):
        g=grouped[grouped.scheme==scheme].set_index("model").loc[MODELS]
        positions=np.arange(len(MODELS))
        ax.barh(positions-.16,g.r2,height=.3,label="Raw R2",color=teal)
        ax.barh(positions+.16,g.log1p_r2,height=.3,label="log1p R2",color=orange)
        ax.axvline(0,color=ink,lw=.8)
        ax.set(title=scheme,xlabel="Held-out R2 (higher is better)",yticks=positions,yticklabels=MODELS)
        ax.invert_yaxis()
        ax.legend(loc="lower right",fontsize=8)
    save(fig,"05_prediction_benchmarks")

    fig,axes=plt.subplots(1,3,figsize=(13,5),constrained_layout=True)
    for ax,g,title in zip(axes[:2],[primary,late],["Unseen months (repeat 42)","Later years: 2021-2022"]):
        ax.scatter(g.observed+1,g.predicted+1,s=22,color=teal,alpha=.6)
        hi=max(g.observed.max(),g.predicted.max())+1
        ax.plot([1,hi],[1,hi],color=orange,lw=1)
        ax.set(xscale="log",yscale="log",xlabel="Observed abundance + 1",ylabel="Predicted abundance + 1",title=title)
    avg=imp.groupby("variable").r2_drop.mean().sort_values()
    axes[2].barh(avg.index,avg.values,color=teal)
    axes[2].axvline(0,color=ink,lw=.7)
    axes[2].set(title="Held-out permutation importance",xlabel="Mean drop in raw R2")
    save(fig,"06_prediction_errors_and_importance")
    histogram_pages = create_histogram_pages(frame, output)
    if pdf is not None:
        _render_pdf(Path(pdf), figures, summary, scores, folds, histogram_pages=histogram_pages)
    return summary


def _render_pdf(path, figures, summary, scores, folds, *, histogram_pages=()):
    """Assemble seven landscape pages; plots remain standalone PNG artifacts."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph
    path.parent.mkdir(parents=True, exist_ok=True)
    width,height=842,595
    c=canvas.Canvas(str(path),pagesize=(width,height))
    c.setTitle("Norwegian Ocean: daily data and plankton prediction")
    style=ParagraphStyle("body",fontName="Helvetica",fontSize=10,leading=14,textColor=colors.HexColor("#243b4a"))
    quant=summary["abundance_quantiles"]
    comparison=pd.DataFrame(summary["comparison"])
    raw=comparison[(comparison.scheme=="Held-out months")&(comparison.model=="Environment + season")].iloc[0]
    seasonal=comparison[(comparison.scheme=="Held-out months")&(comparison.model=="Season only")].iloc[0]
    late=summary["last_window"]
    log_environment=comparison[(comparison.scheme=="Held-out months")&(comparison.model=="Environment + season (log)")].iloc[0]
    log_season=comparison[(comparison.scheme=="Held-out months")&(comparison.model=="Season only (log)")].iloc[0]
    titles=["Where the data exist", "What abundance looks like", "Environmental relationships", "Shared signals and confounding", "Can the other variables predict abundance?", "Prediction errors and practical limits"]
    captions=[
        f"{summary['rows']} positive-abundance rows; {summary['dates']} dates; {summary['year_months']} year-month groups; {summary['pixels']} grid cells. {summary['start']} to {summary['end']}. Same calendar date and grid location; not simultaneous measurements. No retained observations in 2018-2020. Satellite science fields have only 7-8 values each (quality flags: 5); two ice fields are entirely missing. The sampling region changes over time. Locations are shown without a coastline basemap.",
        f"Median {quant['0.5']:,.1f}; mean {summary['mean_abundance']:,.1f}; 95th percentile {quant['0.95']:,.1f}; maximum {quant['1.0']:,.0f} individuals/m3. The largest 10% of rows account for {summary['top_ten_percent_abundance_share']:.0%} of summed row abundances (not an area-integrated population). Boxplots omit outlier markers, not rows. Only positive observations are retained: this dataset cannot teach a model where plankton is absent.",
        "Each point is a retained date/grid observation. Point colours distinguish calendar months; vertical axes are logarithmic. Associations use all rows and are descriptive, without adjustment for season, location or repeated sampling. Chlorophyll and physical fields are model-derived; PAR is an estimate. A correlation is neither a causal effect nor evidence that a feature improves held-out prediction.",
        "Red/blue cells show positive/negative rank correlations among environmental variables. Correlated predictors can substitute for each other, so individual importance is not unique. Shallow chlorophyll averages eight source levels <=10 m. Temperature, salinity and eastward current average up to eight levels; northward current uses only two or three. No combined current-speed feature is used. Precipitation is mm over its source interval, not a verified daily total.",
        f"Month-block CV (3 repeats): environment + season raw R2 = {raw.r2:.3f}, versus {seasonal.r2:.3f} for season alone. Raw and log1p R2 answer different questions; negative R2 means worse than predicting the evaluation-set mean. Each score pools held-out rows before averaging repeats. Later-years windows are 2012-2013, 2014-2020 and 2021-2022, trained only on earlier dates. Geographic folds hold out unbuffered 1-degree blocks and may share dates. These are exploratory comparisons, not a tuned model or independent confirmation.",
        f"Plots use the prespecified raw-target environment + season forest. Final 2021-2022 window: n={late['n']}, raw R2={late['r2']:.3f}, MAE={late['mae']:,.0f} individuals/m3. Month-block bootstrap 95% R2 interval: [{summary['last_window_r2_interval'][0]:.2f}, {summary['last_window_r2_interval'][1]:.2f}], conditional on fitted predictions. Importance permutes one feature at a time in held-out month folds; correlated inputs can mask each other. Prediction here requires same-day environmental inputs: it is not advance forecasting."
    ]
    figures = list(figures) + [entry[0] for entry in histogram_pages]
    titles += [entry[1] for entry in histogram_pages]
    captions += [entry[2] for entry in histogram_pages]
    total_pages = 1 + len(titles)
    # A concise reading guide and numerical comparison precede the figures.
    c.setFillColor(colors.HexColor("#087f8c")); c.setFont("Helvetica-Bold",9)
    c.drawString(34,568,"NORWEGIAN OCEAN / DAILY MATCHED DATA")
    c.setFillColor(colors.HexColor("#243b4a")); c.setFont("Helvetica-Bold",24)
    c.drawString(34,532,"Predictive signal, but uncertain abundance estimates")
    intro = f"<b>{summary['rows']} rows | {summary['dates']} dates | {summary['pixels']} cells | 2009-2022</b><br/>A row pairs positive zooplankton abundance with environmental values at the same calendar date and grid location. The most useful current task is estimating abundance conditional on plankton being observed and same-day covariates being available."
    p=Paragraph(intro,style); _,h=p.wrap(774,100); p.drawOn(c,34,505-h)
    c.setFont("Helvetica-Bold",11); c.drawString(34,423,"Unseen-month performance: 3 repeats of 5-fold month-block validation")
    rows=comparison[comparison.scheme=="Held-out months"].set_index("model").loc[MODELS]
    from reportlab.platypus import Table, TableStyle
    table=Table([["Model", "Raw R2", "log1p R2", "MAE (individuals/m3)"]] +
                [[n, f"{r.r2:.3f}", f"{r.log1p_r2:.3f}", f"{r.mae:,.0f}"] for n,r in rows.iterrows()],
                colWidths=[330,105,105,234], rowHeights=22)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#087f8c")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),10),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf4f5"),colors.white])]))
    table.wrapOn(c,774,200); table.drawOn(c,34,231)
    takeaways = (f"<b>What to take from this:</b> Environmental variables add only a small raw-scale gain over season alone ({raw.r2:.3f} versus {seasonal.r2:.3f}). Large abundance peaks remain difficult to predict. "
                 f"The raw forest's 2021-2022 R2 is {late['r2']:.3f}; later-year transfer is not established. Log-scale models describe relative variation better, but their inverse-transformed predictions are not estimates of mean abundance. "
                 f"The log forest adds little beyond log-seasonality alone (log1p R2 {log_environment.log1p_r2:.3f} versus {log_season.log1p_r2:.3f}). These results do not support a reliable production predictor yet.<br/><br/>"
                 "<b>Analysis choices:</b> 10 environmental inputs plus monthly sine/cosine; no coordinates, year, target components, satellite or ice inputs. Forests use 160 trees, minimum leaf size 5 and 80% candidate features; ridge uses standardized inputs and penalty 10. All learned processing uses training rows only. No hyperparameter search. "
                 "Next work should strengthen independent date/location coverage, recover observation effort and verify source time intervals before tuning more flexible models.")
    p=Paragraph(takeaways,style); _,h=p.wrap(774,190); p.drawOn(c,34,212-h)
    c.setFont("Helvetica",8);c.setFillColor(colors.HexColor("#647784"))
    c.drawString(34,22,"All scores are exploratory held-out evaluations. R2 = 1 is perfect; negative values are worse than the evaluation-set mean.")
    c.drawRightString(808,22,f"1 / {total_pages}"); c.showPage()
    for i,(title,fig,caption) in enumerate(zip(titles,figures,captions),1):
        c.setFillColor(colors.HexColor("#087f8c")); c.setFont("Helvetica-Bold",9)
        c.drawString(34,568,"NORWEGIAN OCEAN / DAILY MATCHED DATA")
        c.setFillColor(colors.HexColor("#243b4a")); c.setFont("Helvetica-Bold",22)
        c.drawString(34,535,title)
        c.drawImage(ImageReader(str(fig)),30,145,width=782,height=375,preserveAspectRatio=True,anchor="c",mask="auto")
        p=Paragraph(caption,style)
        _,h=p.wrap(774,112)
        if h>108: raise ValueError(f"Caption too tall on page {i}: {h}")
        p.drawOn(c,34,132-h)
        c.setFont("Helvetica",8);c.setFillColor(colors.HexColor("#647784"))
        c.drawString(34,22,"Source: norwegian_ocean_daily_simplified.duckdb | 531 rows | Analysis and CSVs accompany this report")
        c.drawRightString(808,22,f"{i+1} / {total_pages}")
        c.showPage()
    c.save()


def create_histogram_pages(frame, output):
    """Write distributions for every input column, plus shallow chlorophyll.

    Return (PNG path, title, caption) records for PDF assembly. All main plots
    use stored values on linear axes; a separate log1p page supplements skewed
    distributions without dropping zeros. Quality flags are categorical masks.
    Existing generated plot files with the same names are replaced.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = frame.copy()
    prepared = prepare_inputs(frame)
    data["chl_mean_le10m"] = prepared["chl_mean_le10m"]
    units = {
        TARGET: "individuals/m3", "spar": "W/m2", "tcc": "fraction", "tp": "mm / source interval",
        "thetao": "degrees C", "bottomT": "degrees C", "so": "practical salinity",
        "uo": "m/s eastward", "vo": "m/s northward", "usi": "m/s eastward (ice)",
        "mlotst": "m", "siconc": "ice area fraction", "sithick": "m",
        "CHL_NN": "log10(mg/m3)", "CHL_OC4ME": "log10(mg/m3)",
        "ADG443_NN": "log10(1/m)", "KD490_M07": "log10(1/m)", "TSM_NN": "log10(g/m3)",
        "A865": "dimensionless exponent", "T865": "dimensionless optical thickness", "IWV": "kg/m2",
        "WQSF": "quality bitmask (hexadecimal)", "time": "calendar date", "year": "calendar year",
        "month": "calendar month", "row": "reference-grid row index", "col": "reference-grid column index",
        "x": "longitude (degrees east)", "y": "latitude (degrees north)",
        "month_sin": "dimensionless", "month_cos": "dimensionless", "chl_mean_le10m": "mg/m3",
    }
    for name in data:
        if name.startswith("chl_"): units[name] = "mg/m3"
        if name.endswith("_reflectance"): units[name] = "dimensionless reflectance"
    metadata = ["time", "year", "month", "row", "col", "x", "y", "month_sin", "month_cos"]
    groups = [
        ("Abundance and surface environment", [TARGET,"spar","tcc","tp","chl_mean_le10m"]),
        ("Physical ocean variables", ["thetao","so","bottomT","mlotst","uo","vo","usi","siconc","sithick"]),
        ("Chlorophyll at individual depths", sorted([c for c in frame if c.startswith("chl_")], key=lambda c:float(c[4:-1].replace("p",".")))),
        ("Satellite retrievals and quality", ["A865","ADG443_NN","CHL_NN","CHL_OC4ME","IWV","KD490_M07","T865","TSM_NN","WQSF"]),
        ("Satellite spectral reflectance", [c for c in frame if c.endswith("_reflectance")]),
        ("Coordinates, dates and seasonal encoding", metadata),
    ]
    listed=[c for _,cols in groups for c in cols]
    if set(listed) != set(data.columns) or len(listed) != len(set(listed)):
        raise ValueError("Every column must appear exactly once in the main histogram atlas")
    records, pages = [], []
    for name in listed:
        s=data[name]
        if name == "time":
            valid=s.dropna()
            records.append(dict(variable=name,unit=units[name],valid=len(valid),missing=int(s.isna().sum()),
                                zero_count=None,minimum=str(valid.min()),median=None,maximum=str(valid.max())))
        else:
            vals=s.to_numpy(dtype=float,na_value=np.nan)
            valid=vals[np.isfinite(vals)]
            records.append(dict(variable=name,unit=units[name],valid=len(valid),missing=len(s)-len(valid),
                                zero_count=int((valid==0).sum()),minimum=float(valid.min()) if len(valid) else None,
                                median=float(np.median(valid)) if len(valid) else None,maximum=float(valid.max()) if len(valid) else None))
    pd.DataFrame(records).to_csv(output/"histogram_statistics.csv",index=False)
    common = (f"Population: {len(frame)} retained positive-abundance rows. Each row has equal weight; repeated locations/dates are not independent samples. "
              "Only missing/nonfinite values are omitted; zero values in predictors are retained. Main axes show stored values without trimming. "
              "Titles give valid and missing counts. These distributions describe the sampled plankton locations, not the whole ocean.")
    for title,columns in groups:
        for start in range(0,len(columns),6):
            fig,axes=plt.subplots(2,3,figsize=(12,7.8),constrained_layout=True)
            for ax,name in zip(axes.flat,columns[start:start+6]):
                s=data[name]
                if name=="time":
                    vals=mdates.date2num(s.dropna().to_numpy())
                    ax.hist(vals,bins=20,color="#087f8c",edgecolor="white",linewidth=.4)
                    ax.xaxis.set_major_locator(mdates.YearLocator(4))
                    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                    zeros=""
                else:
                    numeric=s.to_numpy(dtype=float,na_value=np.nan)
                    vals=numeric[np.isfinite(numeric)]
                    zeros=f" | zero={(vals==0).sum()}"
                    if len(vals)==0:
                        ax.text(.5,.5,"NO VALID VALUES\nEntire column is missing",ha="center",va="center",transform=ax.transAxes,color="#657985")
                        ax.set_xticks([]); ax.set_yticks([])
                    elif name=="WQSF":
                        counts=s.dropna().value_counts().sort_index()
                        ax.bar(range(len(counts)),counts.values,color="#d17b3a")
                        ax.set_xticks(range(len(counts)),[hex(int(v)) for v in counts.index],rotation=30,ha="right",fontsize=8)
                    elif name in ["year","month"]:
                        lo,hi=int(vals.min()),int(vals.max())
                        ax.hist(vals,bins=np.arange(lo-.5,hi+1.5),color="#087f8c",edgecolor="white",linewidth=.5)
                    else:
                        ax.hist(vals,bins=25 if len(vals)>30 else min(8,max(1,len(np.unique(vals)))),color="#087f8c",edgecolor="white",linewidth=.5)
                        ax.ticklabel_format(axis="x",style="sci",scilimits=(-3,4),useOffset=False)
                ax.set_title(f"{name}\nvalid={len(vals)} | missing={len(s)-len(vals)}{zeros}",fontsize=10)
                ax.set_xlabel(units[name],fontsize=9); ax.set_ylabel("Number of rows",fontsize=9)
                ax.tick_params(labelsize=8)
            for ax in axes.flat[len(columns[start:start+6]):]: ax.set_visible(False)
            path=output/f"histograms_{len(pages)+1:02d}.png"
            fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white"); plt.close(fig)
            extra = (" Satellite concentration/attenuation columns labelled log10 are already logarithmic; no exponentiation is applied. WQSF is a categorical bitmask, not a continuous quality score." if title.startswith("Satellite retrievals") else
                     " The shallow chlorophyll mean is a derived predictor; all other plotted columns are stored in the database." if title.startswith("Abundance") else
                     " These are sampling/encoding distributions, not environmental measurements; coordinates and year are not predictors in the benchmark." if title.startswith("Coordinates") else "")
            pages.append((path,f"{title} ({start//6+1}/{(len(columns)+5)//6})",common+extra))
    # Supplementary views retain all finite zeros through an explicit transform.
    fig,axes=plt.subplots(2,3,figsize=(12,7.8),constrained_layout=True)
    for ax,name in zip(axes.flat,[TARGET,"mlotst","tp","chl_mean_le10m","spar","sithick"]):
        v=data[name].to_numpy(dtype=float,na_value=np.nan); v=v[np.isfinite(v)]
        if len(v):
            if (v<0).any(): raise ValueError(f"Negative values in log1p supplement: {name}")
            ax.hist(np.log1p(v),bins=25,color="#d17b3a",edgecolor="white",linewidth=.4)
        else:
            ax.text(.5,.5,"NO VALID VALUES",ha="center",va="center",transform=ax.transAxes)
        ax.set(title=name,xlabel=f"ln(1 + numerical value in {units[name]})",ylabel="Number of rows")
        ax.xaxis.label.set_fontsize(8)
    path=output/"histograms_log_supplement.png"
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)
    pages.append((path,"Skewed distributions: supplementary log views",
                  "These supplement the original-unit histograms. Natural-log ln(1+x) compresses large values while retaining zeros at zero. "
                  "The transform applies to numerical values in the units shown; it does not change the stored data. Missing values are excluded, never replaced with zero."))
    return pages
