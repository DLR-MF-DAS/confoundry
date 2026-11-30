"""Explicit, staged causal holdout workflows.

```python
from confoundry.validation import RealHoldoutOptions, validate_real_holdout
options = RealHoldoutOptions(
    config="experiment.yaml", evaluation_year=2025, training_end_year=2024,
    output_dir="output/holdout", raw_ard_db="raw.duckdb", raw_table="experiment",
)
# output = validate_real_holdout(options)
```

These workflows retain the original scientific routines and staging behavior.
They can perform substantial raster I/O; inspect the options before running.
The residualized workflow supports ``no_download=True`` for local-only runs.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .real import RealHoldoutOptions, validate_real_holdout
    from .residualized import ResidualizedHoldoutOptions, run_residualized_holdout

__all__ = [
    "RealHoldoutOptions",
    "validate_real_holdout",
    "ResidualizedHoldoutOptions",
    "run_residualized_holdout",
]


def __getattr__(name):
    if name in __all__:
        module = "real" if name in __all__[:2] else "residualized"
        return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)
