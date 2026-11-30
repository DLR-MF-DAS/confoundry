"""Ocean measurements and plankton models.

```python
from confoundry import ocean, reports

df = ocean.load_dataframe("data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb")
predictors = ocean.prepare_inputs(df)
reports.save_map(df, "output/pixels.html")
scores = ocean.fit_forest(output="output/forest", configurations=48)
```

The loader excludes zero/nonfinite total abundance. Feature construction
combines chlorophyll depths <=10 m and retains seasonal sine/cosine. Selection
rules and validation schemes are explicit in `features` and `evaluation`.

Model-fitting functions return metrics dictionaries and write models, predictions
and figures under ``output``. Existing fitted outputs are protected. KAN fitting
requires ``uv sync --extra kan``; loading data and running forests do not.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from confoundry.ocean.data import load_dataframe, load_catalog
    from confoundry.ocean.features import prepare_inputs
    from confoundry.ocean.forest import fit_forest, predict_forest
    from confoundry.ocean.benchmark import benchmark_regressors
    from confoundry.ocean.kan import fit_index, predict_index
    from confoundry.ocean.pruning import prune_saved_index
    from confoundry.ocean.simplification import simplify_database

_EXPORTS = {
    "load_dataframe": (".data", "load_dataframe"),
    "load_catalog": (".data", "load_catalog"),
    "prepare_inputs": (".features", "prepare_inputs"),
    "fit_forest": (".forest", "fit_forest"),
    "predict_forest": (".forest", "predict_forest"),
    "benchmark_regressors": (".benchmark", "benchmark_regressors"),
    "fit_index": (".kan", "fit_index"),
    "predict_index": (".kan", "predict_index"),
    "prune_saved_index": (".pruning", "prune_saved_index"),
    "simplify_database": ("confoundry.ocean.simplification", "simplify_database"),
}
__all__ = [
    "load_dataframe",
    "load_catalog",
    "prepare_inputs",
    "fit_forest",
    "predict_forest",
    "benchmark_regressors",
    "fit_index",
    "predict_index",
    "prune_saved_index",
    "simplify_database",
]


def __getattr__(name):
    if name in _EXPORTS:
        module, attr = _EXPORTS[name]
        return getattr(import_module(module, __name__), attr)
    raise AttributeError(name)
