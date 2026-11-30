# Confoundry

A Python library for Earth-observation data, causal analysis, prediction, and
scientific reporting. It covers the drought workflows and Norwegian Ocean
models. Scientific implementations live in domain packages; commands and scripts
parse arguments and call the library.

**[Documentation and API reference](https://dlr-mf-das.github.io/confoundry/)** ·
[Python workflow guide](docs/library.md) ·
[Architecture and migration](https://dlr-mf-das.github.io/confoundry/architecture.html)

## Install

```bash
git clone https://github.com/DLR-MF-DAS/confoundry.git
cd confoundry
uv sync
```

The project installs as a regular Python package. Data, source credentials, and
remote HPC access are supplied separately. Optional KAN training requires
`uv sync --extra kan`.

## Python API

```python
from confoundry import data, causal, reports

frame = data.load_table("drought_ard.duckdb", "drought")
residuals, models = causal.residualize(
    frame, ["precipitation", "ndvi"], fit_end_year=2020,
)
graph_table = causal.discover_graphs(
    "drought.yaml", bootstrap_samples=200, workers=4,
)
effects, dominance = causal.analyze_direct_effects(
    "drought.yaml", target="ndvi", jobs=4,
)
```

| Domain | Functionality |
| --- | --- |
| `confoundry.data` | Downloads, raster ingestion, tables, remote access, covariates, GeoTIFF export |
| `confoundry.downloaders` | Provider classes and shared downloader protocol |
| `confoundry.causal` | Residualization, FCI, DirectLiNGAM, VAR-LiNGAM, diagnostics, effects, interventions, attribution |
| `confoundry.graphs` | Graph grouping, clustering, ordering, prior knowledge |
| `confoundry.prediction` | Future NDVI experiments with graph features and environmental baselines |
| `confoundry.stratification` | Independent land-cover, aridity, and irrigation comparisons |
| `confoundry.validation` | Causal holdouts, staged-data validation, synthetic VAR recovery, land-cover validation |
| `confoundry.ocean` | Measurements, environmental predictors, forests, benchmarks, KANs, saved-model prediction |
| `confoundry.reports` | Raster plots, diagnostics, effect maps, publication populations, atlases, pixel explorers |

Functions accept explicit arguments and return dataframes, arrays, summaries,
figures, or output paths. Database workflows also write their documented
artifacts. Library functions do not parse process arguments or invoke Confoundry
CLIs. Invalid inputs raise ordinary Python exceptions. Plot display is opt-in.

Output policies differ: some workflows replace named result tables, while
aridity, irrigation, and ocean model fits protect existing result directories.
Use explicit destinations and consult the function's documentation.

```python
from confoundry import ocean, reports

df = ocean.load_dataframe()
reports.save_map(df, "output/plankton_map.html")
metrics = ocean.fit_forest(output="output/forest")
predictions = ocean.predict_forest(df, "output/forest/forest.joblib")
```

The ocean loader excludes zero/nonfinite total abundance. A discovered graph,
association, or accurate prediction alone does not establish a causal effect.

## Command line

```bash
uv run confoundry --help
uv run confoundry data gather --help
uv run confoundry causal discover --help
uv run confoundry causal var-interventions --help
uv run confoundry graph cluster --help
uv run confoundry stratify irrigation --help
uv run confoundry validate synthetic --help
uv run confoundry predict ndvi --help
uv run confoundry report diagnostics --help
uv run confoundry ocean forest --output output/forest
```

`python -m confoundry` is equivalent. Existing `scripts/*.py` and
`python -m confoundry.<legacy_module>` commands remain supported through thin
adapters. Interactive loaders retain `df` under `python -i`. Run `uv sync` after
updating an existing checkout.

## Scientific guides

- [Residualization](docs/residualization.md)
- [Per-pixel VAR-LiNGAM](docs/per_pixel_varlingam.md)
- [DirectLiNGAM interventions](docs/per_pixel_directlingam_interventions.md)
- [Reproducing VAR-LiNGAM experiments](docs/varlingam_reproduction.md)
- [Synthetic validation](docs/varlingam_synthetic_validation.md)
- [Aridity stratification](docs/varlingam_aridity_stratification.md)
- [Irrigation stratification](docs/varlingam_irrigation_stratification.md)
- [Land-cover analysis](docs/landcover_directlingam_analysis_README.md)
- [Land-cover validation](docs/landcover_graph_validation_README.md)

## Development

```bash
uv run pytest -q
uv build
uv run python -W error::UserWarning -m confoundry.documentation --output site
uv run python -m http.server 8000 --directory site
```

[AGENTS.md](AGENTS.md) records the repository architecture, audit findings,
scientific invariants, artifact handling, and verification instructions.
GitHub Actions tests the package, builds the distribution and documentation,
and deploys main-branch changes to Pages. Local data and generated scientific
reports are excluded from publication.
