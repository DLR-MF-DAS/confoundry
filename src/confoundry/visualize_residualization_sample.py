"""Compatibility import for :mod:`confoundry.reports.residualization`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.residualization",
    ("visualize_residualization_sample", "report:visualize_residualization_sample"),
)
