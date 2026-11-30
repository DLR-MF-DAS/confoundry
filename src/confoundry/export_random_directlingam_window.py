"""Compatibility import for :mod:`confoundry.data.samples`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "data.samples",
    ("export_random_directlingam_window", "data:export_random_directlingam_window"),
)
