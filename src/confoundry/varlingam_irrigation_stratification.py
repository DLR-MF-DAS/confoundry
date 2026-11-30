"""Compatibility import for :mod:`confoundry.stratification.irrigation`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "stratification.irrigation",
    (
        "varlingam_irrigation_stratification",
        "stratify:varlingam_irrigation_stratification",
    ),
)
