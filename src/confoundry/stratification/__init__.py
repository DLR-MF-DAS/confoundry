"Relate causal-model results to independent environmental covariates.\n\nAnalyze land cover, aridity, or irrigation with explicit input paths. Aridity\nand irrigation require a new or empty output directory and return that path.\nLand-cover analysis returns its summary dictionary. Preserve original pixel\nfootprints and QC populations. Spatial-block intervals account for dependence;\nthese associations do not establish causal effects of the covariates."

from typing import TYPE_CHECKING


from confoundry._lazy import resolve

_EXPORTS = {
    "analyze_landcover": ("stratification.landcover", "analyze_landcover"),
    "analyze_aridity": ("stratification.aridity", "analyze_aridity"),
    "analyze_irrigation": ("stratification.irrigation", "analyze_irrigation"),
}
__all__ = ["analyze_landcover", "analyze_aridity", "analyze_irrigation"]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.stratification.landcover import (
        analyze_landcover as analyze_landcover,
    )
    from confoundry.stratification.aridity import analyze_aridity as analyze_aridity
    from confoundry.stratification.irrigation import (
        analyze_irrigation as analyze_irrigation,
    )
