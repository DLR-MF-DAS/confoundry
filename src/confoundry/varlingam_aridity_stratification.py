"""Compatibility import for :mod:`confoundry.stratification.aridity`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "stratification.aridity",
    ("varlingam_aridity_stratification", "stratify:varlingam_aridity_stratification"),
)
