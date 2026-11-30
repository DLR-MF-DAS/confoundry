"Prediction experiments using graph-derived and environmental features.\n\n``predict_future_ndvi`` evaluates held-out-year NDVI anomaly classes with\nspatial-block cross-validation and optional raw-feature baselines. It returns\nthe output directory. This is future prediction, not contemporaneous causality.\nDownloading and rebuilding input tables occur only when requested explicitly."

from typing import TYPE_CHECKING


from confoundry._lazy import resolve

_EXPORTS = {"predict_future_ndvi": ("prediction.ndvi", "predict_future_ndvi")}
__all__ = ["predict_future_ndvi"]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.prediction.ndvi import predict_future_ndvi as predict_future_ndvi
