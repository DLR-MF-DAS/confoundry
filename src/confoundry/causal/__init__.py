"""DataFrame-first causal-analysis API.

These functions share implementations with the established drought workflows.
They do not download data or parse command-line arguments. A discovered graph or
an effect estimate needs substantive causal assumptions, not just predictive fit.
The original ``python -m confoundry.<workflow>`` commands remain available.
"""

from confoundry._lazy import resolve
from typing import TYPE_CHECKING


def residualize(
    frame,
    variables,
    *,
    fit_end_year=None,
    min_fit_samples=60,
    suffix="_resid",
    expected_suffix="_seasonal_trend",
    include_trend=True,
    seasonal_model="monthly-fixed-effects",
    min_month_samples=3,
):
    """Return ``(augmented_frame, fitted_models)`` after removing season/trend.

    Input needs row, col, year, month and the selected measurement columns.
    ``annual-harmonic`` additionally needs month_sin/month_cos. ``fit_end_year``
    restricts fitting to the training period while retaining later rows for
    evaluation. The input frame is not modified.
    """
    from confoundry.causal.residualization import residualize_dataframe

    return residualize_dataframe(
        frame,
        variables,
        fit_end_year,
        min_fit_samples,
        suffix,
        expected_suffix,
        include_trend,
        seasonal_model,
        min_month_samples,
    )


def fit_pixel_graph(
    frame,
    variables,
    *,
    pixel=(0, 0),
    prior_knowledge=None,
    bootstrap_samples=100,
    min_samples=30,
    min_probability=0.5,
    min_abs_effect=0.05,
    model="directlingam",
    var_lags=1,
    var_criterion="bic",
    var_prune=True,
):
    """Fit one pixel's DirectLiNGAM or VAR-LiNGAM graph.

    Return the existing graph-result dictionary, or None for insufficient data.
    Input rows must belong to one pixel/window; year/month provide time ordering.
    ``prior_knowledge`` is a LiNGAM prior matrix; None leaves all directions
    unspecified. Use ``model='varlingam'`` for lagged discovery. Both models
    require their respective assumptions to support causal interpretation.
    """
    import numpy as np
    from confoundry.causal.discovery import fit_pixel

    if not variables:
        raise ValueError("At least one variable is required")
    prior = (
        np.full((len(variables), len(variables)), -1.0)
        if prior_knowledge is None
        else prior_knowledge
    )
    return fit_pixel(
        pixel,
        frame,
        list(variables),
        prior,
        bootstrap_samples,
        min_samples,
        min_probability,
        min_abs_effect,
        ("row", "col"),
        model_type=model,
        var_lags=var_lags,
        var_criterion=var_criterion,
        var_prune=var_prune,
    )


def estimate_effects(
    frame,
    graph,
    treatment,
    outcome,
    *,
    method="backdoor.linear_regression",
    control_value=-1,
    treatment_value=1,
    fill_value=float("nan"),
    max_workers=1,
):
    """Return a raster-shaped array of per-pixel DoWhy effect estimates.

    Row/column indices are preserved as grid indices. The supplied graph and
    identification assumptions determine whether the estimate is meaningful.
    """
    from confoundry.causal.effects import timeseries_causal_analysis

    return timeseries_causal_analysis(
        frame,
        graph,
        treatment,
        outcome,
        method_name=method,
        control_value=control_value,
        treatment_value=treatment_value,
        fill_value=fill_value,
        max_workers=max_workers,
    )


_EXPORTS = {
    "estimate_database_effects": ("causal.effects", "estimate_database_effects"),
    "discover_fci": ("causal.fci", "discover_fci"),
    "estimate_graph_effects": ("causal.graph_effects", "estimate_graph_effects"),
    "analyze_direct_effects": ("causal.direct", "analyze_direct_effects"),
    "intervene_direct": ("causal.interventions", "intervene_direct"),
    "attribute_processes": ("causal.attribution", "attribute_processes"),
    "diagnose_graphs": ("causal.diagnostics", "diagnose_graphs"),
    "discover_graphs": ("causal.discovery", "discover_graphs"),
    "analyze_var_effects": ("causal.var", "analyze_var_effects"),
    "intervene_var": ("causal.var_interventions", "intervene_var"),
    "residualize_database": ("causal.residualization", "residualize_database"),
    "load_var_postprocess_config": ("causal.dynamics", "load_var_postprocess_config"),
    "matrices_from_graph_row": ("causal.dynamics", "matrices_from_graph_row"),
    "dynamic_effect_matrices": ("causal.dynamics", "dynamic_effect_matrices"),
    "simulate_structural_var": ("causal.dynamics", "simulate_structural_var"),
    "stability_radius": ("causal.dynamics", "stability_radius"),
}
__all__ = [
    "residualize",
    "fit_pixel_graph",
    "estimate_effects",
    "estimate_database_effects",
    "discover_fci",
    "estimate_graph_effects",
    "analyze_direct_effects",
    "intervene_direct",
    "attribute_processes",
    "diagnose_graphs",
    "discover_graphs",
    "analyze_var_effects",
    "intervene_var",
    "residualize_database",
    "load_var_postprocess_config",
    "matrices_from_graph_row",
    "dynamic_effect_matrices",
    "simulate_structural_var",
    "stability_radius",
]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.causal.effects import (
        estimate_database_effects as estimate_database_effects,
    )
    from confoundry.causal.fci import discover_fci as discover_fci
    from confoundry.causal.graph_effects import (
        estimate_graph_effects as estimate_graph_effects,
    )
    from confoundry.causal.direct import (
        analyze_direct_effects as analyze_direct_effects,
    )
    from confoundry.causal.interventions import intervene_direct as intervene_direct
    from confoundry.causal.attribution import attribute_processes as attribute_processes
    from confoundry.causal.diagnostics import diagnose_graphs as diagnose_graphs
    from confoundry.causal.discovery import discover_graphs as discover_graphs
    from confoundry.causal.var import analyze_var_effects as analyze_var_effects
    from confoundry.causal.var_interventions import intervene_var as intervene_var
    from confoundry.causal.residualization import (
        residualize_database as residualize_database,
    )
    from confoundry.causal.dynamics import (
        load_var_postprocess_config as load_var_postprocess_config,
    )
    from confoundry.causal.dynamics import (
        matrices_from_graph_row as matrices_from_graph_row,
    )
    from confoundry.causal.dynamics import (
        dynamic_effect_matrices as dynamic_effect_matrices,
    )
    from confoundry.causal.dynamics import (
        simulate_structural_var as simulate_structural_var,
    )
    from confoundry.causal.dynamics import stability_radius as stability_radius
