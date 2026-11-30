"""Compatibility import for :mod:`confoundry.validation.synthetic`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "validation.synthetic",
    ("validate_varlingam_synthetic", "validate:validate_varlingam_synthetic"),
)
