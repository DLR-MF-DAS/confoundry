"""Argument definitions and thin adapters; scientific code lives in domain packages."""

from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Experiment YAML configuration.",
)
@click.option("--target", default=None, help="Optional target/outcome filter.")
@click.option(
    "--sources", default=None, help="Comma-separated source variables to include."
)
@click.option(
    "--metric",
    "metrics",
    multiple=True,
    default=("scaled_total_effect",),
    help="Numeric DirectLiNGAM effects column to compare. Repeatable.",
)
@click.option(
    "--effects-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Override effects CSV path.",
)
@click.option(
    "--effects-db",
    default=None,
    type=click.Path(path_type=Path),
    help="Override effects DuckDB path.",
)
@click.option(
    "--effects-table", default=None, help="Override effects DuckDB table name."
)
@click.option(
    "--labels-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Use an existing land-cover labels CSV.",
)
@click.option(
    "--labels-db",
    default=None,
    type=click.Path(path_type=Path),
    help="Use an existing DuckDB containing land-cover labels.",
)
@click.option(
    "--labels-table",
    default="landcover_labels",
    show_default=True,
    help="Land-cover label table name.",
)
@click.option(
    "--graph-table",
    default=None,
    help="Graph table used when labels must be generated.",
)
@click.option(
    "--graph-window-size", default=0, show_default=True, type=click.IntRange(min=0)
)
@click.option(
    "--landcover-samples-per-axis",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
)
@click.option(
    "--class-set",
    type=click.Choice(["all", "terrestrial", "vegetation"]),
    default="vegetation",
    show_default=True,
)
@click.option(
    "--min-purity", default=0.8, show_default=True, type=click.FloatRange(0.0, 1.0)
)
@click.option(
    "--min-valid-landcover-fraction",
    default=0.8,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
)
@click.option(
    "--min-class-samples", default=1, show_default=True, type=click.IntRange(min=1)
)
@click.option(
    "--reference-raster",
    default=None,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--worldcover-dir", default=None, type=click.Path(path_type=Path, file_okay=False)
)
@click.option(
    "--download/--no-download",
    default=True,
    show_default=True,
    help="Download missing ESA WorldCover tiles.",
)
@click.option(
    "--overwrite-worldcover",
    is_flag=True,
    help="Redownload WorldCover tiles even when present.",
)
@click.option(
    "--request-timeout", default=60.0, show_default=True, type=click.FloatRange(min=1.0)
)
@click.option(
    "--output-dir", default=None, type=click.Path(path_type=Path, file_okay=False)
)
@click.option(
    "--top-sources", default=12, show_default=True, type=click.IntRange(min=1)
)
@click.option("--show", is_flag=True, help="Display plots interactively.")
def landcover_directlingam_analysis(**kwargs):
    "Join DirectLiNGAM effect rows to land cover and visualize associations."
    return invoke("stratification.landcover", "analyze_landcover", **kwargs)


@click.command(context_settings={"show_default": True})
@click.option(
    "--effects-db", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--effects-csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option("--effects-table", default="pixel_varlingam_effects")
@click.option(
    "--qc-csv",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="All fitted pixels, including QC failures, from prepare_varlingam_paper_outputs.",
)
@click.option("--qc-column", default="primary_eligible")
@click.option(
    "--reference-raster",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Exact raster grid whose zero-based row/col indices were used by gather.",
)
@click.option(
    "--aridity-raster", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--aridity-scale",
    type=click.FloatRange(min=0, min_open=True),
    help="Multiplier for raw AI pixels: 0.0001 for Global-AI v3; 1 for physical AI.",
)
@click.option(
    "--aridity-description",
    default="User-supplied external annual aridity climatology",
    help="Source, baseline, version and DOI for a local raster; recorded in provenance.",
)
@click.option("--aridity-band", default=1, type=click.IntRange(min=1))
@click.option(
    "--download-aridity",
    is_flag=True,
    help="Fetch annual Global-AI v3, pinned Figshare version 5.",
)
@click.option(
    "--aridity-archive-name",
    help="Exact annual AI filename if automatic selection is ambiguous.",
)
@click.option(
    "--cache-dir", default="data/aridity_climatology", type=click.Path(path_type=Path)
)
@click.option(
    "--min-aridity-coverage", default=0.5, type=click.FloatRange(0, 1, min_open=True)
)
@click.option("--target", default="ndvi_resid")
@click.option(
    "--horizon",
    default=12,
    type=click.IntRange(min=0),
    help="Use the saved cumulative response at this horizon.",
)
@click.option(
    "--evaporation-multiplier",
    type=click.Choice(["1", "-1"]),
    default="1",
    help="Explicit sign conversion for signed evaporation effects; magnitudes are unchanged.",
)
@click.option("--quantiles", default=5, type=click.IntRange(2, 10))
@click.option("--block-km", default=100.0, type=click.FloatRange(min=0, min_open=True))
@click.option(
    "--sensitivity-block-km",
    default="50,150",
    help="Comma-separated additional block sizes; empty disables.",
)
@click.option("--min-blocks", default=10, type=click.IntRange(min=3))
@click.option("--bootstrap", default=999, type=click.IntRange(min=99))
@click.option("--permutations", default=4999, type=click.IntRange(min=99))
@click.option("--seed", default=20261005, type=click.IntRange(min=0))
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(path_type=Path),
    help="New or empty output directory.",
)
@click.option("--plots/--no-plots", default=True)
def varlingam_aridity_stratification(**kwargs):
    "Compare saved NDVI responses along an independently mapped aridity gradient.\n\nWrites pixel data, QC coverage, bin summaries, spatial trend tests,\npublication PNG/PDF figures, LaTeX tables and provenance. Input databases\nare opened read-only. Larger P/ET0 means WETTER, not more arid."
    return invoke("stratification.aridity", "analyze_aridity", **kwargs)


@click.command(context_settings={"show_default": True})
@click.option("--effects-db", type=click.Path(exists=True, path_type=Path))
@click.option("--effects-csv", type=click.Path(exists=True, path_type=Path))
@click.option("--effects-table", default="pixel_varlingam_effects")
@click.option("--qc-csv", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--qc-column", default="primary_eligible")
@click.option("--reference-raster", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--source-db",
    type=click.Path(exists=True, path_type=Path),
    help="Alternative: find an original NDVI reference raster in geotiff_catalog.",
)
@click.option(
    "--reference-variable",
    default="modis_ndvi",
    help="Source-catalog variable defining original row/col indices.",
)
@click.option("--irrigation-raster", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--download-irrigation",
    is_flag=True,
    help="Download the FAO GMIA v5 equipped-area percentage grid.",
)
@click.option(
    "--irrigation-kind", type=click.Choice(["gmia", "fraction"]), default="gmia"
)
@click.option(
    "--irrigation-scale",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    help="Raw multiplier for fraction mode only; use .01 for percentages.",
)
@click.option(
    "--irrigation-description", default="FAO GMIA v5; equipped area circa 2005"
)
@click.option(
    "--cropland-raster",
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
    help="Repeat for disjoint native tiles; or give one VRT/mosaic.",
)
@click.option(
    "--download-worldcover",
    is_flag=True,
    help="Download intersecting WorldCover 2021 tiles; can require gigabytes.",
)
@click.option(
    "--cropland-kind",
    type=click.Choice(["categorical", "fraction"]),
    default="categorical",
)
@click.option(
    "--cropland-classes",
    default="40",
    help="Comma-separated crop codes; WorldCover annual cropland is 40.",
)
@click.option(
    "--cropland-scale", type=click.FloatRange(min=0, min_open=True), default=1.0
)
@click.option(
    "--cropland-description",
    default="User-supplied cropland raster; specify product/year for publication",
)
@click.option(
    "--min-cropland-fraction",
    type=click.FloatRange(min=0, max=1, min_open=True),
    default=0.5,
)
@click.option(
    "--min-coverage", type=click.FloatRange(min=0, max=1, min_open=True), default=0.5
)
@click.option("--irrigation-cutpoints", default="0.01,0.20")
@click.option(
    "--aridity-pixels",
    type=click.Path(exists=True, path_type=Path),
    help="pixel_aridity_effects.csv from the aridity experiment, including QC failures.",
)
@click.option("--target", default="ndvi_resid")
@click.option("--horizon", type=click.IntRange(min=0), default=12)
@click.option("--block-km", type=click.FloatRange(min=0, min_open=True), default=100.0)
@click.option(
    "--block-crs",
    default="EPSG:3035",
    help="Metric equal-area CRS; default is for Europe.",
)
@click.option(
    "--sensitivity-block-km",
    default="50,150",
    help="Comma-separated additional sizes; empty disables.",
)
@click.option("--bootstrap-samples", type=click.IntRange(min=19), default=999)
@click.option("--permutations", type=click.IntRange(min=19), default=4999)
@click.option("--min-blocks", type=click.IntRange(min=4), default=10)
@click.option("--seed", type=click.IntRange(min=0), default=20260505)
@click.option("--raster-chunk-cells", type=click.IntRange(min=1, max=64), default=4)
@click.option(
    "--cache-dir", type=click.Path(path_type=Path), default="data/external/irrigation"
)
@click.option("--output-dir", required=True, type=click.Path(path_type=Path))
@click.option("--no-plots", is_flag=True)
def varlingam_irrigation_stratification(**kwargs):
    "Associate independent irrigation exposure with QC and cumulative NDVI effects."
    return invoke("stratification.irrigation", "analyze_irrigation", **kwargs)
