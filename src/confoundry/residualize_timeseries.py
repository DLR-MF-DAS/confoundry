"""Compatibility import for :mod:`confoundry.causal.residualization`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.residualization",
    ("residualize_timeseries", "causal:residualize_timeseries"),
)
