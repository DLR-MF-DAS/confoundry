"""Compatibility import for :mod:`confoundry.reports.effects`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.effects",
    ("visualize_varlingam_effect_maps", "report:visualize_varlingam_effect_maps"),
)
