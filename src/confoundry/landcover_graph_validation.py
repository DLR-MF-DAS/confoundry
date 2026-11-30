"""Compatibility import for :mod:`confoundry.validation.landcover`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "validation.landcover",
    ("validate_graphs_with_landcover", "validate:landcover_graph_validation"),
)
