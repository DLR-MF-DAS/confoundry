"""Maps and scientific reports with explicit inputs and output locations.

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

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ocean.maps import create_map
    from .ocean.atlas import create_atlas
    from .ocean.variables import report_variables
    from .ocean.summary import summarize_models

__all__ = [
    "save_map",
    "create_map",
    "create_atlas",
    "report_variables",
    "summarize_models",
]


def save_map(
    frame, output: str | Path, *, variable="plankton_abundance", month=None
) -> Path:
    """Save an interactive map with full pixel histories; return the HTML path.

    A month limits the displayed locations/colors, not the embedded history.
    Zero total abundance is excluded. Map tiles require internet; the measurement
    table and time-series data are embedded. No browser is opened by this API.
    """
    from .ocean.maps import create_map, write_inspectable_map

    return write_inspectable_map(create_map(frame, variable, month), frame, output)


def __getattr__(name):
    modules = {
        "create_map": "maps",
        "create_atlas": "atlas",
        "report_variables": "variables",
        "summarize_models": "summary",
    }
    if name in modules:
        return getattr(import_module(f".ocean.{modules[name]}", "confoundry"), name)
    raise AttributeError(name)
