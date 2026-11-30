"""Compatibility import for :mod:`confoundry.validation.holdout`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "validation.holdout",
    ("validate_causal_holdout", "validate:causal_holdout_validation"),
)
