# Confoundry

A Python library for Earth-observation data, causal analysis and interpretable
models. Reusable workflows live in `src/confoundry`; scripts are compatibility
entry points that call the library.

**[Documentation and API reference](https://dlr-mf-das.github.io/confoundry/)**

## Install

```bash
git clone https://github.com/DLR-MF-DAS/confoundry.git
cd confoundry
uv sync
```

The project installs as a regular Python package, with no `PYTHONPATH` setup.
For optional KAN training, use `uv sync --extra kan`. Data and source-service
credentials are supplied separately.

## Use from Python

```python
from confoundry import ocean, reports

database = "data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb"
df = ocean.load_dataframe(database)
reports.save_map(df, "output/pixels.html")
pdf = reports.create_atlas(database, output="output/atlas")
scores = ocean.fit_forest(database, output="output/forest")
predicted = ocean.predict_forest(df, "output/forest/forest.joblib")
```

The public API is organized into five domains:

| Module | Purpose |
| --- | --- |
| `confoundry.data` | Read tables, download sources, gather rasters, fetch remote dataframes |
| `confoundry.causal` | Residualize data, discover pixel graphs, estimate causal effects |
| `confoundry.ocean` | Load measurements, construct predictors, fit and reuse plankton models |
| `confoundry.reports` | Interactive maps, data atlases, variable diagnostics and model summaries |
| `confoundry.validation` | Explicit, staged causal holdout workflows |

Library functions accept explicit paths or dataframes and return dataframes,
metrics, output paths or documented result tuples. Defaults resolve relative to
the working directory. Existing fitted outputs are protected. The ocean loader
excludes zero/nonfinite total abundance; see the API for scientific assumptions.

## Command line

```bash
uv run confoundry --help
uv run confoundry ocean load --map
uv run confoundry ocean forest --output output/forest
uv run confoundry report atlas --output output/atlas
uv run confoundry report variables --output output/variables --pdf output/variables.pdf
uv run confoundry download --config-path config.yaml
uv run confoundry gather --help
uv run confoundry discover --help
```

`python -m confoundry` is equivalent. Existing `scripts/*.py` commands and the
original `python -m confoundry.<workflow>` commands remain supported. Interactive
loaders still leave `df` available when run with `python -i`. After updating an
existing checkout, run `uv sync` before using these thin scripts.

## Scientific workflow guides

- [Residualization](docs/residualization.md)
- [Per-pixel VAR-LiNGAM](docs/per_pixel_varlingam.md)
- [DirectLiNGAM interventions](docs/per_pixel_directlingam_interventions.md)
- [Reproducing VAR-LiNGAM experiments](docs/varlingam_reproduction.md)
- [Synthetic validation](docs/varlingam_synthetic_validation.md)
- [Aridity stratification](docs/varlingam_aridity_stratification.md)
- [Irrigation stratification](docs/varlingam_irrigation_stratification.md)

## Development

```bash
uv run pytest
uv build
uv run python -m confoundry.documentation --output site
uv run python -m http.server 8000 --directory site
```

The Pages workflow builds the curated API and scientific guides on pull requests,
and deploys main-branch changes after package/API checks. It publishes no local
data or generated scientific reports. See the
[architecture and migration guide](https://dlr-mf-das.github.io/confoundry/architecture.html)
for the script-to-library mapping and compatibility policy.
