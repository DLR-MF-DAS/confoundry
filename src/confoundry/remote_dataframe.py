"""Compatibility import for :mod:`confoundry.data.remote`."""

from confoundry._compat import redirect

redirect(__name__, "data.remote", ("main", "argparse:remote_dataframe"))
