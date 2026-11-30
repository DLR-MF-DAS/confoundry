"""Compatibility import for :mod:`confoundry.causal.effects`."""

from confoundry._compat import redirect

redirect(__name__, "causal.effects", ("analyse_dataframe", "causal:analysis"))
