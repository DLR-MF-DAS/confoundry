"""Compatibility import for :mod:`confoundry.ocean.simplification`."""

from confoundry._compat import redirect

redirect(__name__, "ocean.simplification", ("main", "argparse:simplify_ocean"))
