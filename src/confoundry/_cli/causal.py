import os

"""Argument definitions and thin adapters; scientific code lives in domain packages."""
from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option("-i", "--input-db", help="A DuckDB database with the input table")
@click.option("-n", "--input-table", help="Input table name")
@click.option("-g", "--graph-file", help="A causal graph file in graphviz format")
@click.option("-t", "--treatment", help="Name of the treatment column")
@click.option("-c", "--outcome", help="Name of the outcome column")
@click.option("-o", "--output-file", help="Name of the output file")
@click.option("-r", "--reference", help="Reference GeoTIFF when saving the result")
@click.option("-w", "--max-workers", help="Number of parallel processes", default=1)
@click.option(
    "--control-value", help="Value of the control for estimate effect", default=0
)
@click.option(
    "--treatment-value", help="Value of the treatment for estimate effect", default=1
)
def analysis(**kwargs):
    "Run estimate database effects."
    return invoke("causal.effects", "estimate_database_effects", **kwargs)


@click.command()
@click.option("-i", "--input-db", help="A DuckDB database with the input table")
@click.option("-n", "--input-table", help="Input table name")
@click.option("-c", "--columns", help="Column names to be used", multiple=True)
@click.option("-o", "--output", help="Output file name for the DuckDB file")
@click.option(
    "-s", "--samples", help="How many rows to sample with replacement", default=2000
)
@click.option(
    "-b", "--bootstrap-samples", help="How many samples for bootstrapping", default=2000
)
@click.option("-p", "--processes", help="Number of processes", default=1)
def graph_discovery(**kwargs):
    "Run discover fci."
    return invoke("causal.fci", "discover_fci", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to the YAML experiment config.",
)
@click.option(
    "--treatment",
    default=None,
    help="Override analysis.treatment from the config.",
)
@click.option(
    "--outcome",
    default=None,
    help="Override analysis.outcome from the config.",
)
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=int,
    help="Number of parallel worker processes.",
)
@click.option("--chunksize", default=1, show_default=True, type=int)
@click.option(
    "--n-bootstrap",
    default=200,
    show_default=True,
    type=int,
    help="Number of bootstrap replicates per pixel. Use 0 to disable uncertainty.",
)
@click.option(
    "--bootstrap-block-size",
    default=1,
    show_default=True,
    type=int,
    help="Block size for time-series bootstrap. Use 1 for ordinary row bootstrap.",
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
    help="Bootstrap confidence interval level.",
)
@click.option(
    "--random-seed",
    default=42,
    show_default=True,
    type=int,
    help="Base random seed for reproducible per-pixel bootstraps.",
)
@click.option("--no-show", is_flag=True, help="Save the plot but do not open a window.")
def per_pixel_analysis(**kwargs):
    "Run config-driven per-pixel causal effect analysis."
    return invoke("causal.graph_effects", "estimate_graph_effects", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to the YAML experiment config.",
)
@click.option(
    "--target",
    "target",
    default=None,
    help="Override target/reference variable, e.g. ndvi. Alias: --outcome.",
)
@click.option(
    "--outcome", "outcome_alias", default=None, help="Deprecated alias for --target."
)
@click.option(
    "--sources",
    default=None,
    help="Comma-separated source variables. Defaults to all graph variables except target and month terms.",
)
@click.option(
    "--point-matrix",
    default=None,
    type=click.Choice(["bootstrap_mean", "consensus", "raw"]),
    help="Point-estimate matrix. Bootstrap uncertainty always uses all saved bootstrap matrices.",
)
@click.option(
    "--low-quantile",
    default=None,
    type=float,
    help="Override low quantile, default config or 0.10.",
)
@click.option(
    "--high-quantile",
    default=None,
    type=float,
    help="Override high quantile, default config or 0.90.",
)
@click.option(
    "--min-samples", default=None, type=int, help="Override analysis_min_samples."
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--include-seasonality-as-source",
    is_flag=True,
    help="Include month_sin/month_cos as source variables.",
)
@click.option(
    "--min-path-abs-effect",
    default=None,
    type=float,
    help="Ignore path edges below this absolute coefficient in path enumeration.",
)
@click.option(
    "--path-top-n",
    default=None,
    type=int,
    help="Number of strongest point-estimate paths to serialize per source/target.",
)
@click.option(
    "--max-paths-per-pair",
    default=None,
    type=int,
    help="Safety cap for simple path enumeration.",
)
@click.option(
    "--effects-db",
    default=None,
    type=click.Path(path_type=Path),
    help="Override effects DuckDB path.",
)
@click.option(
    "--effects-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Override effects CSV path.",
)
@click.option(
    "--dominance-db",
    default=None,
    type=click.Path(path_type=Path),
    help="Override dominance DuckDB path.",
)
@click.option(
    "--dominance-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Override dominance CSV path.",
)
@click.option(
    "--plot-dir",
    default=None,
    type=click.Path(path_type=Path),
    help="Directory for generated PNG maps.",
)
@click.option(
    "--no-plots", is_flag=True, help="Skip generating effect and dominance maps."
)
@click.option(
    "--plots-only",
    is_flag=True,
    help="Rebuild plots from existing effects/dominance outputs without recomputing effects.",
)
@click.option(
    "--no-individual-plots",
    is_flag=True,
    help="Do not write separate effect/uncertainty map PNGs.",
)
@click.option(
    "--no-combined-plots",
    is_flag=True,
    help="Do not write the combined 1x3 effect/uncertainty PNGs.",
)
@click.option(
    "--show", is_flag=True, help="Show plots interactively as they are generated."
)
@click.option("--no-progress", is_flag=True, help="Disable progress bars.")
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=int,
    help="Number of parallel worker processes.",
)
@click.option("--chunksize", default=1, show_default=True, type=int)
def per_pixel_directlingam_analysis(**kwargs):
    "Run per-pixel DirectLiNGAM effect analysis using all bootstrap adjacencies."
    return invoke("causal.direct", "analyze_direct_effects", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to the existing Confoundry experiment YAML.",
)
@click.option(
    "--target",
    "targets_raw",
    multiple=True,
    required=True,
    help="Target variable. Repeat or pass comma-separated targets.",
)
@click.option(
    "--mode",
    type=click.Choice(["counterfactual", "interventional_mean"]),
    default="counterfactual",
    show_default=True,
    help="Observation-specific counterfactual or population interventional mean.",
)
@click.option(
    "--intervention",
    type=(str, str, str),
    multiple=True,
    metavar="SCENARIO VARIABLE SPEC",
    help="Hard intervention. Repeat for multiple variables/scenarios.",
)
@click.option(
    "--mechanism",
    type=(str, str, str),
    multiple=True,
    metavar="SCENARIO EDGE SPEC",
    help="Mechanism intervention, e.g. buffered 'sm_surface->ndvi' scale:0.5.",
)
@click.option(
    "--goal-seek",
    type=(str, str, str, str),
    multiple=True,
    metavar="SCENARIO VARIABLE TARGET GOAL",
    help="Solve for intervention VARIABLE required to make TARGET reach GOAL.",
)
@click.option(
    "--event-filter",
    multiple=True,
    help="Factual/context filter, e.g. --event-filter year=2022 --event-filter month>=6.",
)
@click.option(
    "--reference-filter",
    multiple=True,
    help="Filter the reference pool used by means, quantiles and climatologies.",
)
@click.option(
    "--climatology-by",
    default="month",
    show_default=True,
    help="Comma-separated grouping columns for climatology_* value specifications; empty disables grouping.",
)
@click.option(
    "--event-aggregation",
    type=click.Choice(["none", "mean", "median", "sum"]),
    default="mean",
    show_default=True,
    help="Aggregate selected event observations per pixel, or retain each with 'none'.",
)
@click.option(
    "--point-matrix",
    type=click.Choice(["raw", "consensus", "bootstrap_mean"]),
    default="consensus",
    show_default=True,
)
@click.option("--low-quantile", default=0.10, show_default=True, type=float)
@click.option("--high-quantile", default=0.90, show_default=True, type=float)
@click.option(
    "--min-samples", default=5, show_default=True, type=click.IntRange(1, None)
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--allow-new-edges",
    is_flag=True,
    help="Allow mechanism set/add operations to create edges that are zero in a fitted matrix.",
)
@click.option("--top-paths", default=5, show_default=True, type=click.IntRange(0, None))
@click.option(
    "--min-path-abs-coefficient",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--max-paths-per-pair",
    default=5000,
    show_default=True,
    type=click.IntRange(1, None),
)
@click.option("--output-csv", default=None, type=click.Path(path_type=Path))
@click.option("--components-csv", default=None, type=click.Path(path_type=Path))
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option(
    "--output-table", default="pixel_directlingam_interventions", show_default=True
)
@click.option(
    "--components-table",
    default="pixel_directlingam_intervention_components",
    show_default=True,
)
@click.option("--plot-dir", default=None, type=click.Path(path_type=Path))
@click.option("--no-plots", is_flag=True)
@click.option("--plots-only", is_flag=True)
@click.option(
    "--figure-width", default=8.0, show_default=True, type=click.FloatRange(1.0, None)
)
@click.option(
    "--figure-height", default=8.0, show_default=True, type=click.FloatRange(1.0, None)
)
@click.option(
    "--plot-dpi", default=600, show_default=True, type=click.IntRange(72, None)
)
@click.option("--title/--no-title", "show_title", default=True, show_default=True)
@click.option("--show", is_flag=True)
@click.option("--no-progress", is_flag=True)
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=click.IntRange(1, None),
)
@click.option("--chunksize", default=1, show_default=True, type=click.IntRange(1, None))
def per_pixel_directlingam_interventions(**kwargs):
    "Run general hard, mechanism, and goal-seeking SCM scenarios per pixel."
    return invoke("causal.interventions", "intervene_direct", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to the existing YAML experiment config.",
)
@click.option(
    "--target", default=None, help="Target/reference variable. Alias: --outcome."
)
@click.option(
    "--outcome", "outcome_alias", default=None, help="Deprecated alias for --target."
)
@click.option(
    "--group-a-sources",
    required=True,
    help="Comma-separated sources in comparison group A.",
)
@click.option(
    "--group-b-sources",
    required=True,
    help="Comma-separated sources in comparison group B.",
)
@click.option("--group-a-label", default="group_a", show_default=True)
@click.option("--group-b-label", default="group_b", show_default=True)
@click.option(
    "--group-a-method",
    type=click.Choice(["joint", "max_abs", "rms_abs", "mean_abs", "sum_abs"]),
    default="joint",
    show_default=True,
    help="How group A effects into the target are combined.",
)
@click.option(
    "--group-b-method",
    type=click.Choice(["joint", "max_abs", "rms_abs", "mean_abs", "sum_abs"]),
    default="rms_abs",
    show_default=True,
    help="How group B effects into the target are combined.",
)
@click.option(
    "--upstream-sources",
    default=None,
    help="Optional comma-separated upstream variables for the mediator analysis.",
)
@click.option(
    "--mediators",
    default=None,
    help="Optional comma-separated mediators. Must be supplied with --upstream-sources.",
)
@click.option(
    "--effect-mode",
    type=click.Choice(["direct", "total"]),
    default="direct",
    show_default=True,
    help="Use direct adjacency coefficients or total path effects for group/coupling scores.",
)
@click.option(
    "--point-matrix",
    type=click.Choice(["raw", "consensus", "bootstrap_mean"]),
    default="consensus",
    show_default=True,
    help="Point-estimate adjacency matrix.",
)
@click.option("--low-quantile", default=0.10, show_default=True, type=float)
@click.option("--high-quantile", default=0.90, show_default=True, type=float)
@click.option(
    "--min-samples", default=5, show_default=True, type=click.IntRange(1, None)
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--attribution-min-abs-effect",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, None),
    help="Minimum group score; scores at or below it are assigned to --weak-label.",
)
@click.option(
    "--attribution-equal-ratio",
    default=0.8,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Classify as mixed when min(group scores)/max(group scores) reaches this value.",
)
@click.option("--weak-label", default="weakly_coupled", show_default=True)
@click.option("--mixed-label", default="mixed", show_default=True)
@click.option("--uncertain-label", default="uncertain", show_default=True)
@click.option(
    "--min-class-support",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Relabel a point class as uncertain when its bootstrap support is below this value.",
)
@click.option(
    "--coupling-aggregation",
    type=click.Choice(["max_abs", "rms_abs", "mean_abs", "sum_abs"]),
    default="rms_abs",
    show_default=True,
)
@click.option(
    "--sensitivity-aggregation",
    type=click.Choice(["max_abs", "rms_abs", "mean_abs", "sum_abs"]),
    default="rms_abs",
    show_default=True,
)
@click.option(
    "--mediated-aggregation",
    type=click.Choice(["max_abs", "rms_abs", "mean_abs", "sum_abs"]),
    default="rms_abs",
    show_default=True,
)
@click.option(
    "--coupling-threshold",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--sensitivity-threshold",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--low-low-label", default="low_coupling_low_sensitivity", show_default=True
)
@click.option(
    "--high-low-label", default="high_coupling_low_sensitivity", show_default=True
)
@click.option(
    "--low-high-label", default="low_coupling_high_sensitivity", show_default=True
)
@click.option(
    "--high-high-label", default="high_coupling_high_sensitivity", show_default=True
)
@click.option("--output-csv", default=None, type=click.Path(path_type=Path))
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option(
    "--output-table",
    default="pixel_directlingam_process_attribution",
    show_default=True,
)
@click.option("--plot-dir", default=None, type=click.Path(path_type=Path))
@click.option("--attribution-map", default=None, type=click.Path(path_type=Path))
@click.option(
    "--coupling-sensitivity-map", default=None, type=click.Path(path_type=Path)
)
@click.option("--no-plots", is_flag=True, help="Skip categorical and diagnostic maps.")
@click.option(
    "--plots-only",
    is_flag=True,
    help="Rebuild plots from an existing output CSV without recomputing scores.",
)
@click.option(
    "--diagnostic-maps", is_flag=True, help="Also write continuous score maps."
)
@click.option(
    "--figure-width", default=8.0, show_default=True, type=click.FloatRange(1.0, None)
)
@click.option(
    "--figure-height", default=8.0, show_default=True, type=click.FloatRange(1.0, None)
)
@click.option(
    "--plot-dpi", default=600, show_default=True, type=click.IntRange(72, None)
)
@click.option(
    "--title-font-size",
    default=10.0,
    show_default=True,
    type=click.FloatRange(1.0, None),
)
@click.option(
    "--legend-font-size",
    default=8.0,
    show_default=True,
    type=click.FloatRange(1.0, None),
)
@click.option("--title/--no-title", "show_title", default=True, show_default=True)
@click.option("--show", is_flag=True, help="Show plots interactively.")
@click.option("--no-progress", is_flag=True, help="Disable progress bars.")
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=click.IntRange(1, None),
)
@click.option("--chunksize", default=1, show_default=True, type=click.IntRange(1, None))
def per_pixel_directlingam_process_attribution(**kwargs):
    "Compare source groups and optionally decompose upstream--mediator coupling."
    return invoke("causal.attribution", "attribute_processes", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    help="Path to the YAML config file with experiment parameters",
    required=True,
)
@click.option(
    "--input-db",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Time-series DuckDB. Defaults to the graph-discovery input configured in YAML.",
)
@click.option(
    "--input-table",
    default=None,
    help="Time-series table. Defaults to the graph-discovery input configured in YAML.",
)
@click.option(
    "--graphs-db-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="DuckDB file with graph-discovery output. Defaults to the output configured in YAML.",
)
@click.option(
    "--graphs-table",
    default="pixel_graphs",
    show_default=True,
    help="DuckDB table containing saved graph-discovery rows.",
)
@click.option(
    "--diagnostics-db-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="DuckDB file for diagnostics/statistics. Defaults alongside the graph database.",
)
@click.option(
    "--diagnostics-table",
    default="pixel_graph_diagnostics",
    show_default=True,
    help="DuckDB table name for per-pixel LiNGAM diagnostics/statistics.",
)
@click.option(
    "--window-size",
    default=0,
    show_default=True,
    type=int,
    help="Must match graph-discovery window size.",
)
@click.option("--min-edge-prob", default=0.7, show_default=True, type=float)
@click.option("--min-abs-effect", default=0.01, show_default=True, type=float)
@click.option("--diagnostic-alpha", default=0.05, show_default=True, type=float)
@click.option("--residual-corr-threshold", default=0.2, show_default=True, type=float)
@click.option(
    "--residual-crosslag-corr-threshold",
    default=0.3,
    show_default=True,
    type=float,
)
@click.option("--autocorr-threshold", default=0.3, show_default=True, type=float)
@click.option(
    "--whiteness-lags",
    default=12,
    show_default=True,
    type=click.IntRange(1, None),
    help="Maximum innovation lag for cross-correlation and whiteness tests.",
)
@click.option(
    "--whiteness-bootstrap-samples",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help=(
        "Joint residual-vector bootstrap samples for finite-sample VAR "
        "whiteness calibration; 0 disables calibration."
    ),
)
@click.option(
    "--whiteness-bootstrap-burnin",
    default=200,
    show_default=True,
    type=click.IntRange(0, None),
    help="Simulated burn-in observations for whiteness calibration.",
)
@click.option(
    "--whiteness-bootstrap-seed",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help="Base random seed for reproducible per-pixel whiteness calibration.",
)
@click.option(
    "--whiteness-bootstrap-pixel-limit",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help=(
        "Random graph-pixel limit for a calibration pilot; 0 calibrates all "
        "pixels while retaining analytical diagnostics for every pixel."
    ),
)
@click.option("--probability-band", default=0.1, show_default=True, type=float)
@click.option("--diagnostic-top-n", default=5, show_default=True, type=int)
@click.option(
    "--stability-threshold",
    default=1.0,
    show_default=True,
    type=click.FloatRange(0.0, None, min_open=True),
)
@click.option(
    "--stability-bootstrap-limit",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help="Maximum paired VAR bootstrap matrices for stability; 0 uses all.",
)
@click.option("-w", "--workers", default=1, show_default=True, type=int)
def per_pixel_graph_diagnostics(**kwargs):
    "Compute diagnostics/statistics from saved pixel graph-discovery output."
    return invoke("causal.diagnostics", "diagnose_graphs", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    help="Path to the YAML config file with experiment parameters",
    required=True,
)
@click.option("-b", "--bootstrap-samples", default=200, show_default=True, type=int)
@click.option("--min-samples", default=50, show_default=True, type=int)
@click.option("--min-edge-prob", default=0.7, show_default=True, type=float)
@click.option("--min-abs-effect", default=0.01, show_default=True, type=float)
@click.option("--window-size", default=0, show_default=True, type=int)
@click.option("-w", "--workers", default=1, show_default=True, type=int)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option("--min-year", default=None, type=int)
@click.option("--max-year", default=None, type=int)
@click.option(
    "--model",
    "model_type",
    default=None,
    type=click.Choice(["directlingam", "varlingam"], case_sensitive=False),
    help="Causal-discovery model. Defaults to graph_discovery.model or directlingam.",
)
@click.option(
    "--var-lags",
    default=None,
    type=click.IntRange(min=1),
    help="Maximum VAR lag order. Used only with --model varlingam.",
)
@click.option(
    "--var-criterion",
    default=None,
    type=click.Choice(
        ["none", "aic", "fpe", "hqic", "bic"],
        case_sensitive=False,
    ),
    help="Lag-order criterion; 'none' forces exactly --var-lags.",
)
@click.option(
    "--var-prune/--no-var-prune",
    default=None,
    help="Enable or disable VAR-LiNGAM coefficient pruning.",
)
def per_pixel_graph_discovery(**kwargs):
    "Run pixel-wise causal graph discovery from the command line.\n\nThe input table must contain ``row``, ``col``, ``year``, and ``month``\ncolumns plus all configured variables. DirectLiNGAM writes to the existing\ngraph path. VAR-LiNGAM defaults to a separate ``*_varlingam_graphs.duckdb``\npath and stores lagged matrices alongside the compatible contemporaneous\nfields.\n\nRun ``per_pixel_graph_diagnostics.py`` afterwards to compute diagnostics\nand statistics from the saved graph table."
    return invoke("causal.discovery", "discover_graphs", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--target",
    default=None,
    help="Target variable; defaults to the config target/reference variable.",
)
@click.option(
    "--sources",
    default=None,
    help=("Comma-separated source variables; defaults to every non-target variable."),
)
@click.option("--horizon", default=12, show_default=True, type=click.IntRange(0, None))
@click.option(
    "--point-matrix",
    type=click.Choice(["raw", "consensus", "bootstrap_mean"]),
    default="raw",
    show_default=True,
)
@click.option("--low-quantile", default=0.10, show_default=True, type=float)
@click.option("--high-quantile", default=0.90, show_default=True, type=float)
@click.option(
    "--min-samples", default=50, show_default=True, type=click.IntRange(2, None)
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--stability-threshold",
    default=1.0,
    show_default=True,
    type=click.FloatRange(0.0, None, min_open=True),
    help="Maximum companion-matrix spectral radius; stable models are strictly below this value.",
)
@click.option(
    "--bootstrap-limit",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help="Use at most this many saved bootstrap replicates per pixel; 0 uses all.",
)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option("--graphs-db", default=None, type=click.Path(path_type=Path))
@click.option("--graphs-table", default=None)
@click.option("--output-csv", default=None, type=click.Path(path_type=Path))
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option("--effects-table", default="pixel_varlingam_effects", show_default=True)
@click.option("--summary-table", default="varlingam_effect_summary", show_default=True)
@click.option("--plot-dir", default=None, type=click.Path(path_type=Path))
@click.option(
    "--variable-label",
    "variable_labels",
    multiple=True,
    metavar="RAW=DISPLAY",
    help="Override a variable name in figure text; repeat as needed.",
)
@click.option("--no-plots", is_flag=True)
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=click.IntRange(1, None),
)
def per_pixel_varlingam_analysis(**kwargs):
    "Compute per-pixel VAR-LiNGAM dynamic and cumulative causal effects."
    return invoke("causal.var", "analyze_var_effects", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--target",
    "targets_raw",
    multiple=True,
    required=True,
    help="Target variable; repeat or pass comma-separated variables.",
)
@click.option(
    "--intervention",
    type=(str, str, str),
    multiple=True,
    required=True,
    metavar="SCENARIO VARIABLE SPEC",
    help=(
        "Intervention definition, e.g. wetting soil_moisture_resid "
        "delta:0.05. Repeat variables with the same scenario for a joint intervention."
    ),
)
@click.option(
    "--mode",
    type=click.Choice(["counterfactual", "interventional_mean"]),
    default="interventional_mean",
    show_default=True,
)
@click.option("--horizon", default=12, show_default=True, type=click.IntRange(0, None))
@click.option(
    "--intervention-duration",
    default=1,
    show_default=True,
    type=click.IntRange(1, None),
    help="Number of consecutive months during which the intervention is imposed.",
)
@click.option(
    "--start-year", default=None, type=int, help="Required for counterfactual mode."
)
@click.option(
    "--start-month",
    default=None,
    type=click.IntRange(1, 12),
    help="Required for counterfactual mode.",
)
@click.option(
    "--point-matrix",
    type=click.Choice(["raw", "consensus", "bootstrap_mean"]),
    default="raw",
    show_default=True,
)
@click.option("--low-quantile", default=0.10, show_default=True, type=float)
@click.option("--high-quantile", default=0.90, show_default=True, type=float)
@click.option(
    "--min-samples", default=50, show_default=True, type=click.IntRange(2, None)
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--stability-threshold",
    default=1.0,
    show_default=True,
    type=click.FloatRange(0.0, None, min_open=True),
)
@click.option(
    "--bootstrap-limit",
    default=0,
    show_default=True,
    type=click.IntRange(0, None),
    help="Use at most this many bootstrap replicates per pixel; 0 uses all.",
)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option("--graphs-db", default=None, type=click.Path(path_type=Path))
@click.option("--graphs-table", default=None)
@click.option("--output-csv", default=None, type=click.Path(path_type=Path))
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option(
    "--output-table", default="pixel_varlingam_interventions", show_default=True
)
@click.option(
    "--summary-table", default="varlingam_intervention_summary", show_default=True
)
@click.option("--plot-dir", default=None, type=click.Path(path_type=Path))
@click.option(
    "--variable-label",
    "variable_labels",
    multiple=True,
    metavar="RAW=DISPLAY",
    help="Override a variable name in figure text; repeat as needed.",
)
@click.option("--no-plots", is_flag=True)
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=click.IntRange(1, None),
)
def per_pixel_varlingam_interventions(**kwargs):
    "Run dynamic VAR-LiNGAM interventions and counterfactual trajectories."
    return invoke("causal.var_interventions", "intervene_var", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Experiment YAML configuration.",
)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option("--output-db", default=None, type=click.Path(path_type=Path))
@click.option("--output-table", default=None)
@click.option("--output-config", default=None, type=click.Path(path_type=Path))
@click.option("--graph-db", default=None, type=click.Path(path_type=Path))
@click.option("--fit-end-year", default=None, type=int)
@click.option("--variable", "variables", multiple=True)
@click.option("--suffix", default="_resid", show_default=True)
@click.option("--expected-suffix", default="_seasonal_trend", show_default=True)
@click.option(
    "--min-fit-samples", default=60, show_default=True, type=click.IntRange(min=4)
)
@click.option(
    "--seasonal-model",
    type=click.Choice(
        ["monthly-fixed-effects", "annual-harmonic"], case_sensitive=False
    ),
    default="monthly-fixed-effects",
    show_default=True,
    help=(
        "Seasonal baseline. Monthly fixed effects allow an arbitrary annual "
        "shape; annual harmonic preserves the legacy sine/cosine model."
    ),
)
@click.option(
    "--min-month-samples",
    default=3,
    show_default=True,
    type=click.IntRange(min=1),
    help="Minimum fitting observations required in every calendar month.",
)
@click.option("--trend/--no-trend", default=True, show_default=True)
def residualize_timeseries(**kwargs):
    "Remove seasonality/trend from ARD variables and write residual columns."
    return invoke("causal.residualization", "residualize_database", **kwargs)
