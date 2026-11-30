"""Causal holdouts, synthetic VAR recovery, and independent land-cover validation.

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

from typing import TYPE_CHECKING


from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from confoundry.validation.real import RealHoldoutOptions, validate_real_holdout
    from confoundry.validation.residualized import (
        ResidualizedHoldoutOptions,
        run_residualized_holdout,
    )


from confoundry._lazy import resolve

_EXPORTS = {
    "validate_holdout": ("validation.holdout", "validate_holdout"),
    "validate_landcover": ("validation.landcover", "validate_landcover"),
    "validate_synthetic": ("validation.synthetic", "validate_synthetic"),
    "RealHoldoutOptions": ("validation.real", "RealHoldoutOptions"),
    "validate_real_holdout": ("validation.real", "validate_real_holdout"),
    "ResidualizedHoldoutOptions": (
        "validation.residualized",
        "ResidualizedHoldoutOptions",
    ),
    "run_residualized_holdout": ("validation.residualized", "run_residualized_holdout"),
}
__all__ = [
    "RealHoldoutOptions",
    "validate_real_holdout",
    "ResidualizedHoldoutOptions",
    "run_residualized_holdout",
    "validate_holdout",
    "validate_landcover",
    "validate_synthetic",
]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.validation.holdout import validate_holdout as validate_holdout
    from confoundry.validation.landcover import validate_landcover as validate_landcover
    from confoundry.validation.synthetic import validate_synthetic as validate_synthetic
    from confoundry.validation.real import RealHoldoutOptions as RealHoldoutOptions
    from confoundry.validation.real import (
        validate_real_holdout as validate_real_holdout,
    )
    from confoundry.validation.residualized import (
        ResidualizedHoldoutOptions as ResidualizedHoldoutOptions,
    )
    from confoundry.validation.residualized import (
        run_residualized_holdout as run_residualized_holdout,
    )
