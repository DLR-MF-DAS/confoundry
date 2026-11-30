"""DataFrame-first causal-analysis API.

These functions share implementations with the established drought workflows.
They do not download data or parse command-line arguments. A discovered graph or
an effect estimate needs substantive causal assumptions, not just predictive fit.
The original ``python -m confoundry.<workflow>`` commands remain available.
"""

__all__ = ["residualize", "fit_pixel_graph", "estimate_effects"]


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
    from .residualize_timeseries import residualize_dataframe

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
    from .per_pixel_graph_discovery import fit_pixel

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
    from .analysis import timeseries_causal_analysis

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
