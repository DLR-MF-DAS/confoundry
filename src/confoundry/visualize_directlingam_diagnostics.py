"""Compatibility import for :mod:`confoundry.reports.diagnostics`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.diagnostics",
    ("visualize_diagnostics", "report:visualize_directlingam_diagnostics"),
)
