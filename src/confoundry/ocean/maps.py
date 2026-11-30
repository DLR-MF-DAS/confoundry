"""Interactive pixel maps with complete retained monthly histories."""

from pathlib import Path
from importlib.resources import files


def map_points(frame, variable="plankton_abundance", month=None, positive_only=False):
    """Collapse repeated monthly locations to one point per grid pixel."""
    import pandas as pd

    required = {"time", "row", "col", "x", "y", variable, "plankton_abundance"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing map columns: {sorted(missing)}")
    selected = frame[frame.plankton_abundance.notna() & (frame.plankton_abundance > 0)]
    if month:
        selected = selected[
            selected.time.dt.to_period("M") == pd.Period(month, freq="M")
        ]
    if selected.empty:
        raise ValueError("No measurements match the selected map dates")
    points = selected.groupby(["row", "col"], as_index=False).agg(
        x=("x", "first"),
        y=("y", "first"),
        value=(variable, "mean"),
        months=("time", "nunique"),
        plankton_max=("plankton_abundance", "max"),
    )
    if positive_only:
        points = points[points.plankton_max > 0].copy()
    if points.empty:
        raise ValueError("No pixels have positive plankton abundance in these dates")
    period = (
        selected.time.min().strftime("%Y-%m")
        + " to "
        + selected.time.max().strftime("%Y-%m")
    )
    return points, period


def create_map(frame, variable="plankton_abundance", month=None, positive_only=False):
    """Return a Plotly map; no Graphviz or additional packages are required."""
    from html import escape
    import plotly.graph_objects as go

    points, period = map_points(frame, variable, month, positive_only)
    background = points.value.isna()
    if variable == "plankton_abundance":
        background |= points.value <= 0
    fig = go.Figure()
    for mask, name, colored in [
        (
            background,
            "Zero / missing" if variable == "plankton_abundance" else "Missing value",
            False,
        ),
        (~background, "Measured value", True),
    ]:
        subset = points[mask]
        if subset.empty:
            continue
        marker = dict(size=4, color="#72828e", opacity=0.5)
        if colored:
            marker = dict(
                size=8,
                color=subset.value.to_numpy(),
                colorscale="Viridis",
                opacity=0.9,
                showscale=True,
                colorbar=dict(title="Mean value", thickness=14),
            )
        fig.add_trace(
            go.Scattermap(
                lat=subset.y.to_numpy(),
                lon=subset.x.to_numpy(),
                mode="markers",
                name=name,
                marker=marker,
                customdata=subset[["row", "col", "months", "value", "plankton_max"]]
                .to_numpy()
                .tolist(),
                hovertemplate=(
                    "Pixel (%{customdata[0]:.0f}, %{customdata[1]:.0f})"
                    "<br>Lon %{lon:.4f}, lat %{lat:.4f}"
                    "<br>" + escape(variable) + ": %{customdata[3]:.5g}"
                    "<br>Months with plankton coverage: %{customdata[2]:.0f}"
                    "<br>Maximum plankton abundance: %{customdata[4]:.5g}<extra></extra>"
                ),
            )
        )
    subtitle = f"Mean per pixel · {period} · {len(points):,} pixels"
    if positive_only:
        subtitle += " · positive plankton only"
    fig.update_layout(
        title=dict(
            text="Norwegian Ocean · "
            + escape(variable)
            + "<br><sup>"
            + subtitle
            + "</sup>",
            x=0.02,
            xanchor="left",
        ),
        map=dict(style="carto-positron", center=dict(lon=15, lat=67.5), zoom=4.4),
        height=780,
        margin=dict(l=0, r=0, t=90, b=15),
        legend=dict(orientation="h", x=0.02, y=0.02, bgcolor="rgba(255,255,255,0.9)"),
        font=dict(family="Arial, sans-serif"),
    )
    return fig


def pixel_payload(frame):
    """JSON-safe pixel histories, preserving large integer flags exactly."""
    import math
    import numbers
    import pandas as pd

    def scalar(value):
        if pd.isna(value):
            return None
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        if isinstance(value, numbers.Integral):
            return str(value) if abs(value) > 2**53 - 1 else int(value)
        if isinstance(value, numbers.Real):
            return float(value) if math.isfinite(value) else None
        return str(value)

    selected = frame[
        frame.plankton_abundance.notna()
        & (frame.plankton_abundance > 0)
        & frame.plankton_abundance.map(math.isfinite)
    ]
    pixels = {}
    for (row, col), group in selected.sort_values("time").groupby(["row", "col"]):
        pixels[f"{int(row)}:{int(col)}"] = [
            [scalar(value) for value in record]
            for record in group.itertuples(index=False, name=None)
        ]
    return {"columns": list(frame.columns), "pixels": pixels}


def write_inspectable_map(fig, frame, path):
    """Embed complete retained pixel histories alongside the map, without a server."""
    import json

    payload = json.dumps(pixel_payload(frame), allow_nan=False)
    for character in "<>&\u2028\u2029":
        payload = payload.replace(character, f"\\u{ord(character):04x}")
    template = (
        files("confoundry.ocean")
        .joinpath("ocean_map_inspector.html")
        .read_text(encoding="utf-8")
    )
    plot = fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id="ocean-map",
        config={"scrollZoom": True, "displaylogo": False},
    )
    html = template.replace("<!-- MAP -->", plot).replace("/* PIXEL_DATA */", payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
