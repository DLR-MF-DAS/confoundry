"""Scientific reports across drought, causal models, and ocean observations.

Create raster views, adjacency summaries, graph diagnostics, residualization
figures, VAR effect maps, dominance maps, and quality populations for publication.
Ocean atlases and pixel explorers use the same domain API.

```python
from confoundry import ocean, reports
df = ocean.load_dataframe("ocean.duckdb")
reports.save_map(df, "output/pixels.html")
pdf = reports.create_atlas("ocean.duckdb", output="output/atlas")
```

Data atlases work without a cached map image or network access. Supplying
``map_preview`` displays an existing map image with its attribution intact.
Variable reports use whole-month grouped validation; model summaries read
previously fitted results rather than silently fitting new models.
"""

from confoundry._lazy import resolve
from typing import TYPE_CHECKING


from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from confoundry.ocean.maps import create_map
    from confoundry.ocean.atlas import create_atlas
    from confoundry.ocean.variables import report_variables
    from confoundry.ocean.summary import summarize_models


def save_map(
    frame, output: str | Path, *, variable="plankton_abundance", month=None
) -> Path:
    """Save an interactive map with full pixel histories; return the HTML path.

    A month limits the displayed locations/colors, not the embedded history.
    Zero total abundance is excluded. Map tiles require internet; the measurement
    table and time-series data are embedded. No browser is opened by this API.
    """
    from confoundry.ocean.maps import create_map, write_inspectable_map

    return write_inspectable_map(create_map(frame, variable, month), frame, output)


_EXPORTS = {
    "plot_database": ("reports.rasters", "plot_database"),
    "map_two_sources": ("reports.dominance", "map_two_sources"),
    "plot_adjacency": ("reports.adjacency", "plot_adjacency"),
    "prepare_paper_outputs": ("reports.paper", "prepare_paper_outputs"),
    "plot_bootstrap_graphs": ("reports.bootstraps", "plot_bootstrap_graphs"),
    "report_diagnostics": ("reports.diagnostics", "report_diagnostics"),
    "plot_residualization": ("reports.residualization", "plot_residualization"),
    "map_var_effects": ("reports.effects", "map_var_effects"),
    "create_map": ("ocean.maps", "create_map"),
    "create_atlas": ("ocean.atlas", "create_atlas"),
    "report_variables": ("ocean.variables", "report_variables"),
    "summarize_models": ("ocean.summary", "summarize_models"),
}
__all__ = [
    "save_map",
    "create_map",
    "create_atlas",
    "report_variables",
    "summarize_models",
    "plot_database",
    "map_two_sources",
    "plot_adjacency",
    "prepare_paper_outputs",
    "plot_bootstrap_graphs",
    "report_diagnostics",
    "plot_residualization",
    "map_var_effects",
]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.reports.rasters import plot_database as plot_database
    from confoundry.reports.dominance import map_two_sources as map_two_sources
    from confoundry.reports.adjacency import plot_adjacency as plot_adjacency
    from confoundry.reports.paper import prepare_paper_outputs as prepare_paper_outputs
    from confoundry.reports.bootstraps import (
        plot_bootstrap_graphs as plot_bootstrap_graphs,
    )
    from confoundry.reports.diagnostics import report_diagnostics as report_diagnostics
    from confoundry.reports.residualization import (
        plot_residualization as plot_residualization,
    )
    from confoundry.reports.effects import map_var_effects as map_var_effects
    from confoundry.ocean.maps import create_map as create_map
    from confoundry.ocean.atlas import create_atlas as create_atlas
    from confoundry.ocean.variables import report_variables as report_variables
    from confoundry.ocean.summary import summarize_models as summarize_models
