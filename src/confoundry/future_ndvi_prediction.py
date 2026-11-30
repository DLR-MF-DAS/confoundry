"""Compatibility import for :mod:`confoundry.prediction.ndvi`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "prediction.ndvi",
    ("predict_future_ndvi", "predict:future_ndvi_prediction"),
)
