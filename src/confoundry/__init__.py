"""Confoundry: Earth-observation data, causal analysis, and interpretable models.

Start with the domain APIs:

- `confoundry.data`: load tables, fetch remote data, gather raster catalogues.
- `confoundry.causal`: residualize time series, discover graphs, estimate effects.
- `confoundry.ocean`: load pixel measurements, construct predictors, fit models.
- `confoundry.reports`: maps, data atlases, variable diagnostics, model summaries.
- `confoundry.validation`: causal holdouts, synthetic recovery, land-cover validation.
- `confoundry.graphs`: signatures, grouping, clustering, ordering and prior knowledge.
- `confoundry.prediction`: held-out-year NDVI anomaly prediction.
- `confoundry.stratification`: land-cover, aridity and irrigation comparisons.
- `confoundry.downloaders`: source-provider classes and the shared protocol.

Install the project with ``uv sync``. Use ``confoundry --help`` or
``python -m confoundry --help`` for command equivalents. Existing module commands
and scripts remain compatibility entry points. Defaults refer to the current
working directory; library functions accept explicit paths and never parse argv.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("confoundry")
except PackageNotFoundError:
    __version__ = "0.2.3"

__all__ = [
    "data",
    "causal",
    "graphs",
    "prediction",
    "stratification",
    "ocean",
    "reports",
    "validation",
    "downloaders",
]


def __getattr__(name):
    if name in __all__:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(name)
