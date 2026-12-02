"""Illustrated report for a nested daily-ocean regression search.

Uses saved out-of-fold predictions, never training predictions as performance.
ReportLab is optional until PDF rendering is requested. Figures and numerical
summaries remain separate local scientific artifacts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from confoundry.ocean.data import load_dataframe
from confoundry.ocean.features import prepare_inputs
from confoundry.ocean.model_search import prediction_inputs, SelectedEnsemble, DAY_FEATURES
from confoundry.ocean.overview import ENVIRONMENT, SEASON, TARGET, _scores, create_histogram_pages


def _r2(y,p):
    return 1-float(np.sum((y-p)**2)/np.sum((y-y.mean())**2))


def _bootstrap(y,p,baseline,groups):
    if not (len(y)==len(p)==len(baseline)==len(groups)):
        raise ValueError("Paired bootstrap arrays must have matching lengths")
    rng=np.random.default_rng(2026)
    blocks=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    draws=[]
    for _ in range(1000):
        idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        yy,pp,bb=y[idx],p[idx],baseline[idx]
        if np.ptp(yy):
            draws.append([_r2(yy,pp),_r2(np.log1p(yy),np.log1p(pp)),_r2(yy,pp)-_r2(yy,bb)])
    intervals=np.quantile(draws,[.025,.975],axis=0)
    return dict(raw_r2_interval=intervals[:,0].tolist(),log_r2_interval=intervals[:,1].tolist(),
                delta_raw_r2_vs_original_interval=intervals[:,2].tolist(),blocks=len(blocks))


def create_regression_report(database, search_directory, overview_directory, pdf):
    """Write an expanded PDF and diagnostic PNG/CSV/JSON artifacts.

    Search inputs must be complete outputs of ``run_regression_search``.
    Existing generated report/diagnostic paths are replaced. No models are
    selected from the outer performance results in this rendering function.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder=Path(search_directory)
    overview=Path(overview_directory)
    summary=json.loads((folder/"summary.json").read_text())
    scores=pd.read_csv(folder/"scores.csv")
    folds=pd.read_csv(folder/"fold_scores.csv")
    predictions=pd.read_csv(folder/"outer_predictions.csv")
    membership=pd.read_csv(folder/"outer_split_membership.csv")
    selections=json.loads((folder/"outer_selections.json").read_text())
    frame=load_dataframe(database).sort_values(["time","row","col"]).reset_index(drop=True)
    X=prediction_inputs(frame)
    y=frame[TARGET].to_numpy()
    diagnostics={"performance":[],"seasonal_variance":{}}
    for scheme in ["Held-out months","Later years","Held-out locations"]:
        baseline=predictions[(predictions.scheme==scheme)&(predictions.method=="Original forest")&(predictions.objective=="baseline")].set_index("row_index")
        for method in ["Selected raw","Selected log"]:
            g=predictions[(predictions.scheme==scheme)&(predictions.method==method)].sort_values("row_index")
            f=frame.iloc[g.row_index]
            groups=(np.floor(f.x).astype(int).astype(str)+":"+np.floor(f.y).astype(int).astype(str)
                    if scheme=="Held-out locations" else f.time.dt.to_period("M").astype(str)).to_numpy()
            obs,p=g.observed.to_numpy(),g.predicted.to_numpy()
            b=baseline.loc[g.row_index].predicted.to_numpy()
            diagnostics["performance"].append(dict(scheme=scheme,method=method,**_scores(obs,p),
                median_absolute_error=float(np.median(abs(obs-p))),
                factor_two_fraction=float(((p>=obs/2)&(p<=obs*2)).mean()),
                rmsle=float(np.sqrt(np.mean((np.log1p(obs)-np.log1p(p))**2))),
                **_bootstrap(obs,p,b,groups)))
    for name,values in [("raw",y),("log1p",np.log1p(y))]:
        means=pd.Series(values).groupby(frame.month).transform("mean").to_numpy()
        diagnostics["seasonal_variance"][name]=float(_r2(values,means))
    primary=predictions[(predictions.scheme=="Held-out months")&(predictions.method=="Selected raw")].sort_values("row_index")
    secondary=predictions[(predictions.scheme=="Held-out months")&(predictions.method=="Selected log")].sort_values("row_index")
    peak=y>=np.quantile(y,.9)
    diagnostics["peak_error_share"]=float(np.sum((y[peak]-primary.predicted.to_numpy()[peak])**2)/np.sum((y-primary.predicted.to_numpy())**2))
    diagnostics["peak_rows"]=int(peak.sum())
    diagnostics["months"]=int(frame.time.dt.to_period("M").nunique())
    # Holdout diagnostics: use the frozen final forward window, not a new fit.
    last=predictions[(predictions.scheme=="Later years")&(predictions.fold==2)&(predictions.method=="Selected raw")].sort_values("row_index")
    lastbase=predictions[(predictions.scheme=="Later years")&(predictions.fold==2)&(predictions.method=="Original forest")&(predictions.objective=="baseline")].set_index("row_index")
    diagnostics["last_window"]={**_scores(last.observed,last.predicted),"n":len(last),**_bootstrap(
        last.observed.to_numpy(),last.predicted.to_numpy(),lastbase.loc[last.row_index].predicted.to_numpy(),
        frame.iloc[last.row_index].time.dt.to_period("M").astype(str).to_numpy())}
    # Cross-fitted de-seasonalization: month climatologies use outer training only.
    residual_x=pd.DataFrame(index=frame.index,columns=ENVIRONMENT,dtype=float)
    residual_y=np.full(len(frame),np.nan)
    permutation=[]
    perm_groups={"Light (PAR)":["spar"],"Mixing":["mlotst"],"Temperature":["thetao","bottomT"],
                 "Salinity":["so"],"Chlorophyll":["chl_mean_le10m"],"Cloud":["tcc"],"Precipitation":["tp"],
                 "Currents":["uo","vo"],"Seasonal encoding":SEASON+DAY_FEATURES}
    for fold in range(5):
        split=membership[(membership.scheme=="Held-out months")&(membership.fold==fold)]
        train=split.loc[split.role=="train","row_index"].to_numpy()
        test=split.loc[split.role=="test","row_index"].to_numpy()
        target_mean=pd.Series(np.log1p(y[train]),index=train).groupby(frame.month.iloc[train]).mean()
        residual_y[test]=np.log1p(y[test])-frame.month.iloc[test].map(target_mean).fillna(np.log1p(y[train]).mean()).to_numpy()
        for name in ENVIRONMENT:
            means=X.iloc[train].groupby(frame.month.iloc[train])[name].mean()
            residual_x.loc[test,name]=X.loc[test,name].to_numpy()-frame.month.iloc[test].map(means).fillna(X.loc[train,name].mean()).to_numpy()
        choice=next(r for r in selections if r['scheme']=="Held-out months" and r['fold']==fold and r['objective']=="raw")
        with threadpool_limits(limits=1):
            model=SelectedEnsemble(choice['configs'],"raw").fit(X.iloc[train],y[train])
            base=model.predict(X.iloc[test]); base_error=np.sum((y[test]-base)**2)
            rng=np.random.default_rng(400+fold)
            for group,columns in perm_groups.items():
                deltas=[]
                for _ in range(10):
                    shuffled=X.iloc[test].copy()
                    order=rng.permutation(len(test))
                    shuffled.loc[:,columns]=shuffled[columns].to_numpy()[order]
                    pred=model.predict(shuffled)
                    deltas.append(float(np.sum((y[test]-pred)**2)-base_error))
                permutation.append(dict(fold=fold,group=group,delta_sse=float(np.mean(deltas))))
    associations=[]
    for name in ENVIRONMENT:
        associations.append(dict(variable=name,unadjusted_rho=float(spearmanr(X[name],np.log1p(y)).statistic),
                                 seasonal_anomaly_rho=float(spearmanr(residual_x[name],residual_y).statistic)))
    associations=pd.DataFrame(associations)
    associations.to_csv(folder/"season_adjusted_associations.csv",index=False)
    pd.DataFrame(permutation).to_csv(folder/"group_permutation_importance.csv",index=False)
    diagnostics["season_adjusted_associations"]=associations.to_dict("records")
    ranges=pd.cut(y,[0,100,500,2000,5000,np.inf],labels=["1-100","101-500","501-2000","2001-5000",">5000"])
    errors=[]
    for method,g in [("Selected raw",primary),("Selected log",secondary)]:
        for label in ranges.categories:
            keep=np.asarray(ranges==label)
            p=g.predicted.to_numpy()[keep];obs=y[keep]
            errors.append(dict(method=method,abundance_range=label,n=len(obs),mae=float(np.mean(abs(p-obs))),
                               bias=float(np.mean(p-obs)),factor_two_fraction=float(((p>=obs/2)&(p<=obs*2)).mean())))
    pd.DataFrame(errors).to_csv(folder/"errors_by_abundance.csv",index=False)
    (folder/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold"})
    teal,orange,ink="#087f8c","#d17b3a","#243b4a"
    pages=[]
    def save(fig,name,title,caption):
        path=folder/(name+".png");fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)
        pages.append((path,title,caption))

    fig,axes=plt.subplots(1,2,figsize=(12,7),constrained_layout=True)
    for ax,objective,metric,title in zip(axes,["raw","log"],["r2","log1p_r2"],["Optimize exact abundance","Optimize relative / log abundance"]):
        g=scores[(scores.scheme=="Held-out months")&(scores.objective==objective)].sort_values(metric)
        ax.barh(g.method,g[metric],color=[orange if n.startswith("Selected") else teal for n in g.method])
        ax.axvline(0,color=ink,lw=.6);ax.set(title=title,xlabel="Nested held-out raw R2" if objective=="raw" else "Nested held-out log1p R2")
        reference="Original forest log" if objective=="log" else "Original forest"
        original=scores[(scores.scheme=="Held-out months")&(scores.method==reference)&(scores.objective=="baseline")].iloc[0][metric]
        ax.axvline(original,color=orange,ls="--",lw=1,label="Original forest (matching target)")
        ax.legend(fontsize=8,loc="lower right")
    save(fig,"tuned_01_families","Which methods hold up outside their tuning data?",
         "Each family is tuned separately inside the outer training folds. Orange 'Selected' bars evaluate selection across all families, including a possible three-family ensemble. No outer-fold scores choose the winning configuration. Rankings here are descriptive, not an additional model-selection step. Dashed lines show the corresponding raw- or log-target original forest on the same five outer month folds; the previous report averaged three repeats, so its score differs slightly.")

    fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
    schemes=["Held-out months","Later years","Held-out locations"]
    for ax,metric,title in zip(axes,["r2","log1p_r2"],["Original-unit accuracy","Relative / log-scale accuracy"]):
        for j,method in enumerate(["Original forest","Original forest log","Selected raw","Selected log"]):
            g=scores[(scores.method==method)&((scores.objective=="baseline") if method.startswith("Original forest") else True)].set_index("scheme").loc[schemes]
            ax.bar(np.arange(3)+(j-1.5)*.19,g[metric],width=.18,label=method,color=["#9ca9af","#b7a08a",teal,orange][j])
        ax.axhline(0,color=ink,lw=.6);ax.set(xticks=range(3),xticklabels=["New months","Later years","New 1-degree cells"],ylabel="R2",title=title)
        ax.legend(fontsize=8)
    save(fig,"tuned_02_generalization","Different prediction tasks have different answers",
         "Later-years performance pools three forward windows (2012-2013, 2014-2020, 2021-2022), each tuned only on preceding dates using expanding inner windows. Geographic folds keep 1-degree cells together but are unbuffered and can share dates. These are different target populations: their R2 scores should not be treated as interchangeable estimates of one deployment setting. Negative R2 is worse than the evaluation-set mean.")

    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,g,name in zip(axes[0],[primary,secondary],["Raw-MSE selection","Log-MSE selection"]):
        ax.scatter(g.observed+1,g.predicted+1,s=14,alpha=.55,color=teal)
        limit=max(g.observed.max(),g.predicted.max())+1
        ax.plot([1,limit],[1,limit],color=orange,lw=1)
        ax.set(xscale="log",yscale="log",xlabel="Observed abundance + 1",ylabel="Predicted abundance + 1",title=name)
    for g,name,color in [(primary,"Raw selection",teal),(secondary,"Log selection",orange)]:
        cal=g.copy();cal["bin"]=pd.qcut(cal.predicted,5,duplicates="drop")
        curve=cal.groupby("bin",observed=True)[["observed","predicted"]].mean()
        axes[1,0].plot(curve.predicted,curve.observed,"o-",label=name,color=color)
    hi=max(primary.predicted.max(),secondary.predicted.max(),4000)
    axes[1,0].plot([0,hi],[0,hi],ls="--",color="#9ca9af")
    axes[1,0].set(xlabel="Mean prediction in prediction quintile",ylabel="Mean observed abundance",title="Calibration of mean abundance");axes[1,0].legend(fontsize=8)
    e=pd.DataFrame(errors)
    for j,name in enumerate(["Selected raw","Selected log"]):
        v=e[e.method==name]
        axes[1,1].bar(np.arange(5)+(j-.5)*.35,v.mae,width=.35,label=name,color=[teal,orange][j])
    axes[1,1].set(xticks=range(5),xticklabels=ranges.categories,xlabel="Observed abundance (individuals/m3)",ylabel="Mean absolute error",title="Where predictions fail");axes[1,1].tick_params(axis="x",labelsize=8);axes[1,1].legend(fontsize=8)
    save(fig,"tuned_03_errors","Prediction errors, calibration and abundance peaks",
         f"All points are outer held-out month predictions. The largest approximately 10% of observed abundances ({diagnostics['peak_rows']} rows) contribute {diagnostics['peak_error_share']:.0%} of the raw-selected procedure's total squared error. Calibration groups rows by predicted value, then compares mean observed and predicted abundance. Log-target inversion emphasizes relative error and is not an unbiased estimate of mean concentration. No large observations were removed or winsorized.")

    fig,axes=plt.subplots(1,3,figsize=(13,5.5),constrained_layout=True)
    between=[diagnostics['seasonal_variance'][k] for k in ['raw','log1p']]
    axes[0].bar(["Raw abundance","log1p abundance"],between,color=teal,label="Between calendar-month means")
    axes[0].bar(["Raw abundance","log1p abundance"],1-np.array(between),bottom=between,color="#cbd7dc",label="Within calendar months")
    axes[0].set(ylim=(0,1),ylabel="Fraction of total variation",title="Seasonality does not fix peak size");axes[0].legend(fontsize=7,loc="upper left")
    positions=np.arange(len(associations))
    axes[1].barh(positions-.16,associations.unadjusted_rho,height=.3,label="Unadjusted",color="#9ca9af")
    axes[1].barh(positions+.16,associations.seasonal_anomaly_rho,height=.3,label="After seasonal climatology",color=teal)
    axes[1].set(yticks=positions,yticklabels=associations.variable,xlim=(-1,1),xlabel="Spearman correlation",title="How much is shared seasonality?");axes[1].legend(fontsize=7)
    importance=pd.DataFrame(permutation).groupby('group').delta_sse.sum()/np.sum((y-y.mean())**2)
    importance=importance.sort_values()
    axes[2].barh(importance.index,importance.values,color=orange);axes[2].axvline(0,color=ink,lw=.5)
    axes[2].set(xlabel="Drop in pooled held-out raw R2",title="Grouped permutation importance")
    save(fig,"tuned_04_seasonality","Seasonal structure versus additional environmental information",
         "Left: descriptive variance decomposition using all-data calendar-month means, NOT out-of-sample performance. Middle: seasonal climatologies for both predictors and log abundance are fitted on outer training rows and subtracted from held-out rows. Residual associations still mix location, year and other confounders. Right: related variables (including all seasonal encodings) are shuffled together within held-out folds. This measures model dependence, not causal effects; correlated groups can substitute for each other.")

    fig,axes=plt.subplots(1,3,figsize=(13,5.5),constrained_layout=True)
    learning=pd.read_csv(folder/"learning_curves.csv")
    for fold,g in learning.groupby("fold"):
        axes[0].plot(g.train_rows,g.r2,"o-",alpha=.55,label=f"Fold {fold+1}")
    axes[0].axhline(0,color=ink,lw=.5);axes[0].set(xlabel="Rows retained for fitting",ylabel="Outer-fold raw R2",title="Learning curves vary by held-out block");axes[0].legend(fontsize=7)
    early=frame.time<pd.Timestamp('2021-01-01');late=~early
    z=StandardScaler().fit(X.loc[early,ENVIRONMENT])
    shift=pd.Series(np.median(z.transform(X.loc[late,ENVIRONMENT]),axis=0)-np.median(z.transform(X.loc[early,ENVIRONMENT]),axis=0),index=ENVIRONMENT).sort_values()
    axes[1].barh(shift.index,shift.values,color=teal);axes[1].axvline(0,color=ink,lw=.5)
    axes[1].set(xlabel="Median shift / earlier-period standard deviation",title="2021-2022 differs from training")
    axes[2].scatter(frame.loc[early,'x'],frame.loc[early,'y'],s=14,alpha=.4,label="Before 2021",color=teal)
    axes[2].scatter(frame.loc[late,'x'],frame.loc[late,'y'],s=22,alpha=.7,label="2021-2022",color=orange)
    axes[2].set(xlabel="Longitude",ylabel="Latitude",title="Sampling geography also changes");axes[2].legend(fontsize=8)
    save(fig,"tuned_05_coverage_shift","Data coverage and changing sampling conditions",
         "Learning curves refit each outer fold's already selected raw model on nested subsets of training months; choices are held fixed, not retuned at each size. Each line uses one untouched outer test fold, so unstable curves indicate block sensitivity, not a precise sample-size forecast. Standardization for the shift plot uses only pre-2021 data. Sampling changes confound geographic and temporal transfer; these maps show observations, not area-wide coverage.")

    # Numerical summary first, followed by new diagnostics, original overview
    # figures and the complete distribution atlas (no obsolete benchmark text).
    original_pages=[
        (overview/'01_sampling_and_coverage.png',"Data coverage and sampling structure",
         f"{len(frame)} positive-abundance rows on {frame.time.nunique()} dates, in {diagnostics['months']} year-month groups and {len(frame[['row','col']].drop_duplicates())} grid cells. No retained observations in 2018-2020. Environmental values are calendar-date matched at reference-grid centres. Sparse satellite and ice variables are excluded from modelling. All nonmissing predictor zeros remain valid values."),
        (overview/'02_abundance_and_seasonality.png',"Abundance distributions and seasonal patterns",
         "Abundance spans 1 to 24,020 individuals/m3, with median 473. The seasonal boxplots use a log axis and omit outlier markers, not rows. This visual emphasis explains why the seasonal signal looks stronger than raw-scale R2. All prediction evaluations retain the large peaks. Zero total abundance was excluded according to the established data contract."),
        (overview/'03_environment_relationships.png',"Environmental relationships in the sampled population",
         "Descriptive associations use all retained rows. Scatter plots do not adjust for season, location or year. Source environmental products are not direct simultaneous measurements of conditions at the CPR instrument; daily model fields, date-labelled surface fields and overpass retrievals have different temporal support."),
        (overview/'04_correlations.png',"Environmental predictors are correlated",
         "Chlorophyll, light, mixed-layer depth and temperature share information. The derived chlorophyll predictor averages eight source levels at <=10 m. Northward and eastward currents have unequal depth support, so no combined current speed is included. Precipitation remains mm over its source interval, not a verified daily total.")]
    hist=create_histogram_pages(frame,overview)
    _render_pdf(Path(pdf),summary,diagnostics,scores,folds,original_pages+pages+hist)
    return diagnostics


def _render_pdf(path,summary,diagnostics,scores,folds,pages):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph,Table,TableStyle
    path.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(path),pagesize=(842,595));c.setTitle("Norwegian Ocean: data overview and nested regression benchmark")
    ink=colors.HexColor("#243b4a");teal=colors.HexColor("#087f8c")
    style=ParagraphStyle("body",fontName="Helvetica",fontSize=10,leading=14,textColor=ink)
    total=3+len(pages)
    def heading(title):
        c.setFillColor(teal);c.setFont("Helvetica-Bold",9);c.drawString(34,568,"NORWEGIAN OCEAN / DAILY DATA / EXPANDED REGRESSION STUDY")
        c.setFillColor(ink);c.setFont("Helvetica-Bold",22);c.drawString(34,534,title)
    def paragraph(text,top,width=774):
        p=Paragraph(text,style);_,h=p.wrap(width,500);p.drawOn(c,34,top-h);return top-h
    def footer(number):
        c.setFillColor(colors.HexColor("#647784"));c.setFont("Helvetica",8)
        c.drawString(34,22,"531 positive observations | 112 dates | Same-day environmental inputs | Exploratory, not external confirmation")
        c.drawRightString(808,22,f"{number} / {total}");c.showPage()
    heading("The strongest tested approach depends on the objective")
    raw=next(x for x in diagnostics['performance'] if x['scheme']=='Held-out months' and x['method']=='Selected raw')
    log=next(x for x in diagnostics['performance'] if x['scheme']=='Held-out months' and x['method']=='Selected log')
    paragraph(f"<b>{summary['candidate_count']} configurations across {len(summary['families'])} model groups (including reference and seasonal models), plus diverse ensembles.</b> Raw-abundance squared error is the primary objective; log1p error is reported separately. Nested validation keeps model selection inside each training set. A broad search cannot establish an 'absolute best' algorithm, and added complexity did not produce a consistent improvement across settings.",505)
    rows=[["Validation setting","Model / selection","Raw R2","log1p R2","MAE"]]
    for scheme in ['Held-out months','Later years','Held-out locations']:
        for method in ['Original forest','Original forest log','Selected raw','Selected log']:
            r=scores[(scores.scheme==scheme)&(scores.method==method)&((scores.objective=="baseline") if method.startswith("Original forest") else True)].iloc[0]
            rows.append([scheme,method,f"{r.r2:.3f}",f"{r.log1p_r2:.3f}",f"{r.mae:,.0f}"])
    table=Table(rows,colWidths=[160,210,100,100,204],rowHeights=18)
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),teal),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),10),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf4f5'),colors.white])]))
    table.wrapOn(c,774,230);table.drawOn(c,34,188)
    last=diagnostics['last_window']
    paragraph(f"<b>What these numbers support:</b> Exact abundance remains difficult. On unseen months, the raw-selected procedure has R2 {raw['r2']:.3f}, with a month-block bootstrap interval [{raw['raw_r2_interval'][0]:.2f}, {raw['raw_r2_interval'][1]:.2f}]. The log-selected procedure reaches log1p R2 {log['log1p_r2']:.3f}. In the final forward window alone (2021-2022, n={last['n']}), raw selection gives R2 {last['r2']:.3f} and MAE {last['mae']:,.0f} individuals/m3. Pooled forward scores above also include earlier windows. A good score in one setting does not establish general reliability.",166)
    footer(1)
    heading("Selected models, uncertainty and practical interpretation")
    top=505
    for objective,description in [('raw','For exact concentrations'),('log','For relative / log-scale variation')]:
        choice=summary['final_selections'][objective]
        members='; '.join(cfg['family']+' ('+cfg['target']+' target; '+', '.join(f'{k}={v}' for k,v in cfg['params'].items())+')' for cfg in choice['configs'])
        top=paragraph(f"<b>{description}:</b> final all-data training selection: {members}. "+("Predictions are averaged arithmetically." if objective=='raw' else "Predictions are averaged on the log1p scale and inverted.")+" These fitted models are saved locally; their full-data training fit is not a new validation result.",top)-15
    top=paragraph(f"<b>Accuracy at the individual-row level:</b> on held-out months, raw selection places {raw['factor_two_fraction']:.0%} of predictions within a factor of two of observed abundance; log selection places {log['factor_two_fraction']:.0%} within that range. Raw-selection median absolute error is {raw['median_absolute_error']:,.0f} individuals/m3, while MAE is {raw['mae']:,.0f}: large misses matter. The largest ~10% of abundances account for {diagnostics['peak_error_share']:.0%} of raw squared error.",top)-15
    top=paragraph("<b>How to use the result:</b> retain the original forest as a reference for exact abundance: broader tuning does not consistently beat it on unseen months. The final ensemble is a research candidate, not an established replacement. For relative seasonal patterns, the log-selected model is more informative, but its inverse-transformed output is not an unbiased estimate of mean concentration. Positive-only sampling cannot support absence prediction or unconditional ocean abundance maps.",top)-15
    paragraph("<b>Uncertainty:</b> intervals resample complete held-out month blocks (geographic blocks for spatial evaluation), holding predictions fixed. They reflect evaluation-population sensitivity, not every source of model-training uncertainty. No observation-level prediction interval or guaranteed coverage is claimed. More independent sampling occasions and verified sampling effort would address limitations that a more flexible regressor cannot fix.",top)
    footer(2)
    heading("Methods and reproducibility")
    top=505
    paragraphs=[
        "<b>Predictors:</b> ten environmental variables (PAR, mixed-layer thickness, shallow temperature, salinity, shallow chlorophyll, cloud cover, precipitation, bottom temperature, eastward and northward currents); original monthly sine/cosine; and three day-of-year sine/cosine harmonics. The day-of-year phase accounts for leap years. The original-forest candidates use only the original 12 inputs. Seasonal-only candidates use seasonal encodings. No location, year, target components, satellite or ice inputs enter prediction.",
        "<b>Selection and evaluation:</b> five outer year-month-grouped folds; five outer unbuffered 1-degree spatial folds; three forward windows. Each outer training set has a separate three-fold inner search with the same block type; time inner folds expand forward. Targets, scaling, spline knots and imputation are fitted inside training only. Eligibility requires >=80% finite training coverage and >=3 distinct values. Early stopping is disabled or iteration counts fixed; held-out data never control fit duration. Candidate definitions and all split memberships are exported.",
        "<b>Targets and ensembles:</b> raw and log1p target versions are tested separately, alongside positive Tweedie models. Except for reference models, targets are standardized within training for numerical stability (Tweedie targets use positive mean scaling). Outputs are clipped below at zero. Log predictions use expm1 without smearing correction. Within inner validation, the best single configuration is compared with an equal-weight ensemble of the best three distinct families. Raw-MSE and log-MSE selections are independent.",
        "<b>Metrics:</b> Raw R2 evaluates abundance on its original scale; RMSE and MAE are in individuals/m3; log1p R2 uses ln(1+abundance). Outer predictions are pooled before scoring, so metrics weight rows, not sampling dates equally. Negative R2 is worse than the evaluation-set mean; the actual deployable training-mean baseline is exported separately. Family rankings on outer folds are descriptive and were not used to select the final all-data model. Learning curves hold outer-fold selected configurations fixed.",
        "<b>Scope:</b> the original data and test period were inspected in earlier reports. This is exploratory nested validation, not fresh external confirmation or causal analysis. Candidate hyperparameter ranges are finite. The same-day fields do not constitute an advance forecast. Source time-interval ambiguities and spatial/depth support remain as documented in the variable overview.",
        '<b>Primary references:</b> <link href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html" color="#087f8c">scikit-learn: nested versus non-nested validation</link>; <link href="https://catboost.ai/docs/en/concepts/loss-functions-regression" color="#087f8c">CatBoost regression objectives</link>; <link href="https://xgboost.readthedocs.io/en/stable/parameter.html" color="#087f8c">XGBoost objectives and parameters</link>. Numerical details: candidates.json, inner_trials.csv, outer_predictions.csv, outer_split_membership.csv, diagnostics.json and manifest.json.'
    ]
    for text in paragraphs: top=paragraph(text,top)-11
    if top<35: raise ValueError(f"Methods page overflows: {top}")
    footer(3)
    for i,(path_image,title,caption) in enumerate(pages,4):
        heading(title)
        c.drawImage(ImageReader(str(path_image)),30,145,width=782,height=375,preserveAspectRatio=True,anchor='c',mask='auto')
        bottom=paragraph(caption,132)
        if bottom<35: raise ValueError(f"Caption overflow: {title}")
        footer(i)
    c.save()
