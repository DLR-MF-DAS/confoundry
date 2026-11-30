"""Compatibility import for :mod:`confoundry.reports.paper`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.paper",
    ("prepare_varlingam_paper_outputs", "report:prepare_varlingam_paper_outputs"),
)
