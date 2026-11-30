"""Compatibility import for :mod:`confoundry.stratification.landcover`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "stratification.landcover",
    (
        "compare_directlingam_effects_with_landcover",
        "stratify:landcover_directlingam_analysis",
    ),
)
