# Confoundry from Python

Confoundry covers the whole Earth-observation workflow. The public domain APIs
are `data`, `downloaders`, `causal`, `graphs`, `prediction`, `stratification`,
`validation`, `ocean`, and `reports`. Install the package with `uv sync` and
import it normally; no source-path manipulation is needed.

## Drought data and causal discovery

The YAML file identifies the experiment and variables. Paths passed to these
functions can be strings or `pathlib.Path` values. Configuration-relative paths
retain the established experiment-directory conventions.

```python
from confoundry import data, causal, reports

# These calls perform downloads and raster ingestion, respectively.
# Configure source credentials and accessible raster locations first.
source_reports = data.download("experiments/drought.yaml")
summary = data.gather_from_config("experiments/drought.yaml", max_workers=4)

# Read measurements, then work entirely with pandas if desired.
frame = data.load_table("experiments/drought_ard.duckdb", "drought")
residuals, models = causal.residualize(
    frame, ["precipitation", "ndvi"], fit_end_year=2020,
)
```

A catalogue describes raster files. Gathering reads those rasters and creates
pixel measurements; loading the catalogue alone does not do that.

To persist residuals and generate a matching configuration for discovery:

```python
residuals, fitted_models = causal.residualize_database(
    "experiments/drought.yaml",
    output_db="/work/results/residuals.duckdb",
    output_config="/work/results/residuals.yaml",
    graph_db="/work/results/graphs.duckdb",
    fit_end_year=2020,
)
graph_table = causal.discover_graphs(
    "/work/results/residuals.yaml",
    model_type="varlingam", var_lags=3,
    output_db="/work/results/graphs.duckdb",
    max_year=2020, bootstrap_samples=200, workers=4,
)
```

DirectLiNGAM is the default discovery model. VAR-LiNGAM requires consecutive
monthly observations and a zero spatial-window radius. For VAR-LiNGAM, the
established naming convention adds `_varlingam` to the graph database path when
necessary; explicitly pass the resulting path to downstream functions. Keep
fit and evaluation periods explicit when assessing held-out performance.
`causal.discover_fci` provides the separate pooled bootstrap FCI workflow.

## Effects, interventions, and diagnostics

```python
effects = causal.analyze_var_effects(
    "/work/results/residuals.yaml", target="ndvi_resid", horizon=12,
    graphs_db="/work/results/graphs_varlingam.duckdb",
    output_db="/work/results/effects.duckdb", jobs=4,
)
diagnostics = causal.diagnose_graphs(
    "/work/results/residuals.yaml",
    graphs_db_path="/work/results/graphs_varlingam.duckdb",
    diagnostics_db_path="/work/results/diagnostics.duckdb",
)
report_path = reports.report_diagnostics(
    diagnostics_db="/work/results/diagnostics.duckdb",
    output_dir="/work/results/diagnostic_report",
)
```

For contemporaneous DirectLiNGAM use `causal.analyze_direct_effects`;
`causal.intervene_direct` and `causal.intervene_var` implement the respective
intervention workflows. `causal.attribute_processes` compares groups of drivers.
`causal.estimate_effects` accepts a dataframe and a supplied DoWhy graph;
`causal.estimate_graph_effects` uses saved pixel graphs and experiment settings.
The `causal.dynamics` reference documents matrix orientation, dynamic effects,
structural innovations, simulation, and stability checks.

These functions return computed tables while retaining configured CSV,
DuckDB, and figure outputs. `analyze_direct_effects` returns two tables:
effect estimates and dominance summaries. Graph and effect assumptions must be
justified independently of predictive accuracy.

## Graph organization

```python
from confoundry import graphs

pixels = graphs.group_graphs(
    db="/work/results/graphs_varlingam.duckdb",
    mode="signed", out_prefix="/work/results/graph_groups",
)
clusters = graphs.cluster_graphs(
    db="/work/results/graphs_varlingam.duckdb",
    n_clusters=6, output_dir="/work/results/clusters",
)
```

Grouping identifies common graph signatures. Clustering compares adjacency
features. `graphs.order_graphs` applies deterministic graph ordering from an
experiment configuration. These workflows write named tables into the selected
graph database and return the annotated pixel table. `graphs.prior_knowledge`
builds LiNGAM prior matrices from explicit ancestor constraints.

## Validation, prediction, and environmental stratification

```python
from confoundry import validation, prediction, stratification

holdout_dir = validation.validate_holdout(
    "experiments/drought.yaml", evaluation_years=(2021,),
    training_end_year=2020, graph_training_max_year=2020,
    output_dir="/work/results/holdout",
)
```

- `validation.validate_synthetic` checks VAR-LiNGAM recovery against simulated
  systems; it returns its output directory.
- `validation.validate_landcover` evaluates graph features against independent
  land-cover labels. It can download WorldCover when its `download` option is
  enabled; use `download=False` with local inputs.
- `validation.validate_real_holdout` and `run_residualized_holdout` retain the
  staged-data workflows and their options dataclasses.
- `prediction.predict_future_ndvi` evaluates future NDVI anomaly classes using
  graph features and raw environmental baselines. This is classification, not
  plankton regression. Downloading/regathering require explicit options.
- `stratification.analyze_landcover` returns an effect/land-cover summary.
- `stratification.analyze_aridity` and `analyze_irrigation` return output
  directories containing covariate alignment, QC populations, spatial-block
  summaries, tests, and provenance. Supply external rasters or enable the
  explicit download options. Existing nonempty output directories are protected.

All options, defaults, and return values are in the corresponding domain API
reference. The detailed scientific guides explain the experiment assumptions.

## Reports and ocean workflows

`reports.plot_database` returns a Matplotlib figure of raster values and
histograms; it does not display a window by default. `reports.plot_residualization`
creates a sample-series figure. `reports.map_var_effects`, `map_two_sources`,
`plot_adjacency`, and `plot_bootstrap_graphs` visualize graph/model outputs.
`reports.prepare_paper_outputs` materializes quality populations and filtered
effect tables, including writes to the selected effects database.

```python
from confoundry import ocean, reports

df = ocean.load_dataframe()
reports.save_map(df, "output/plankton_map.html")
reports.create_atlas(output="output/atlas")
metrics = ocean.fit_forest(output="output/forest")
predictions = ocean.predict_forest(df, "output/forest/forest.joblib")
```

The ocean loader excludes zero/nonfinite total plankton abundance. KAN fitting
is optional (`uv sync --extra kan`). Use only trusted saved model files.

## Compatibility and errors

Existing scripts and `python -m confoundry.<legacy_module>` commands still work.
Prefer canonical domain imports in new Python code. Legacy import modules
forward to the same implementations, including globals used by existing tests.
Library functions raise ordinary Python errors; CLI adapters format errors for
the terminal. CLI options preserve their previous defaults, including interactive
display where applicable. Python plotting defaults to no automatic display.

The complete migration map is generated on the architecture page from the same
registry that defines the unified CLI. Use `confoundry --help` and each command's
`--help` to discover all workflows.
