import pandas as pd
import plotly.graph_objects as go

from dashboard.styles import COLORS
from dashboard.components import status_color


def style_figure(fig, title, height=380):

    fig.update_layout(
        title={
            "text": title,
            "x": 0.04,
            "font": {
                "size": 18,
                "color": COLORS["text"]
            }
        },
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={
            "family": "Arial, sans-serif",
            "color": COLORS["text"],
            "size": 12
        },
        height=height,
        margin={
            "l": 30,
            "r": 30,
            "t": 65,
            "b": 40
        },
        hoverlabel={
            "bgcolor": COLORS["surface_light"],
            "font_color": COLORS["text"]
        },
        legend={
            "orientation": "h",
            "y": -0.15,
            "x": 0
        }
    )

    fig.update_xaxes(
        gridcolor=COLORS["border"],
        zerolinecolor=COLORS["border"]
    )

    fig.update_yaxes(
        gridcolor=COLORS["border"],
        zerolinecolor=COLORS["border"]
    )

    return fig


def empty_chart(title, message="No data available"):

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={
            "size": 14,
            "color": COLORS["muted"]
        }
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return style_figure(fig, title)


def status_donut(distribution):

    if not distribution:

        return empty_chart("Monitoring health")

    labels = list(distribution.keys())

    values = list(distribution.values())

    fig = go.Figure(
        go.Pie(
            labels=[
                label.title()
                for label in labels
            ],
            values=values,
            hole=0.76,
            marker={
                "colors": [
                    status_color(label)
                    for label in labels
                ],
                "line": {
                    "color": COLORS["surface"],
                    "width": 5
                }
            },
            textinfo="percent",
            sort=False,
            hovertemplate=(
                "%{label}<br>"
                "%{value} runs"
                "<extra></extra>"
            )
        )
    )

    fig.add_annotation(
        text=(
            f"<b>{sum(values)}</b>"
            "<br>RUNS"
        ),
        x=0.5,
        y=0.5,
        showarrow=False,
        font={
            "size": 23,
            "color": COLORS["text"]
        }
    )

    return style_figure(
        fig,
        "Monitoring health",
        350
    )


def alert_distribution(alerts):

    if not alerts:

        return empty_chart("Incident composition")

    df = pd.DataFrame(alerts)

    counts = (
        df.groupby(
            ["alert_type", "severity"]
        )
        .size()
        .reset_index(name="count")
    )

    fig = go.Figure()

    for severity in ["critical", "warning"]:

        subset = counts[
            counts["severity"] == severity
        ]

        fig.add_trace(
            go.Bar(
                x=subset["count"],
                y=subset["alert_type"].str.replace(
                    "_", " "
                ),
                name=severity.title(),
                orientation="h",
                marker_color=status_color(
                    severity
                )
            )
        )

    fig.update_layout(
        barmode="stack",
        xaxis_title="Number of alerts"
    )

    return style_figure(
        fig,
        "Incident composition",
        350
    )


def feature_drift_chart(
    feature_results,
    warning_threshold=0.10,
    critical_threshold=0.25
):

    if not feature_results:

        return empty_chart(
            "Feature drift intelligence",
            "Feature drift results unavailable"
        )

    df = pd.DataFrame(feature_results)

    if "psi" not in df.columns:

        return empty_chart(
            "Feature drift intelligence"
        )

    df["psi"] = pd.to_numeric(
        df["psi"],
        errors="coerce"
    )

    df = df.dropna(subset=["psi"])

    df = df.sort_values(
        "psi",
        ascending=True
    )

    if df.empty:

        return empty_chart(
            "Feature drift intelligence"
        )

    fig = go.Figure(
        go.Bar(
            x=df["psi"],
            y=df["feature"],
            orientation="h",
            marker_color=[
                status_color(value)
                for value in df["severity"]
            ],
            text=[
                f"{value:.4f}"
                for value in df["psi"]
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}<br>"
                "PSI: %{x:.4f}"
                "<extra></extra>"
            )
        )
    )

    fig.add_vline(
        x=warning_threshold,
        line_dash="dot",
        line_color=COLORS["warning"],
        annotation_text="Warning"
    )

    fig.add_vline(
        x=critical_threshold,
        line_dash="dash",
        line_color=COLORS["critical"],
        annotation_text="Critical"
    )

    fig.update_layout(
        xaxis_title="Population Stability Index",
        showlegend=False
    )

    fig.update_xaxes(
        range=[
            0,
            max(
                df["psi"].max() * 1.25,
                critical_threshold * 1.5
            )
        ]
    )

    return style_figure(
        fig,
        "Feature drift intelligence",
        max(450, len(df) * 28 + 100)
    )


def performance_chart(performance):

    metrics = performance.get(
        "metrics", {}
    )

    if not metrics:

        return empty_chart(
            "Model performance",
            "Performance metrics unavailable"
        )

    names = []
    reference = []
    current = []

    for name, values in metrics.items():

        baseline_value = values.get(
            "baseline",
            values.get(
                "baseline_value",
                values.get("reference")
            )
        )

        current_value = values.get(
            "current",
            values.get("current_value")
        )

        if (
            baseline_value is not None
            and current_value is not None
        ):

            names.append(
                name.replace("_", " ").upper()
            )

            reference.append(baseline_value)
            current.append(current_value)

    if not names:

        return empty_chart(
            "Model performance",
            "Metric comparison unavailable"
        )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Reference",
            x=names,
            y=reference,
            marker_color=COLORS["accent"],
            text=[
                f"{value:.1%}"
                for value in reference
            ],
            textposition="outside"
        )
    )

    fig.add_trace(
        go.Bar(
            name="Production",
            x=names,
            y=current,
            marker_color=COLORS["critical"],
            text=[
                f"{value:.1%}"
                for value in current
            ],
            textposition="outside"
        )
    )

    fig.update_layout(
        barmode="group"
    )

    fig.update_yaxes(
        range=[0, 1.15],
        tickformat=".0%"
    )

    return style_figure(
        fig,
        "Reference vs production performance",
        420
    )


def prediction_gauge(
    psi,
    warning_threshold=0.10,
    critical_threshold=0.25
):

    if psi is None:

        return empty_chart(
            "Prediction drift",
            "Prediction drift unavailable"
        )

    maximum = max(
        1.0,
        psi * 1.2,
        critical_threshold * 1.5
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=psi,
            number={
                "valueformat": ".4f",
                "font": {
                    "size": 36
                }
            },
            gauge={
                "axis": {
                    "range": [0, maximum],
                    "tickcolor": COLORS["muted"]
                },
                "bar": {
                    "color": COLORS["accent"],
                    "thickness": 0.30
                },
                "bgcolor": COLORS["surface"],
                "borderwidth": 0,
                "steps": [
                    {
                        "range": [
                            0,
                            warning_threshold
                        ],
                        "color": "#395437"
                    },
                    {
                        "range": [
                            warning_threshold,
                            critical_threshold
                        ],
                        "color": "#796039"
                    },
                    {
                        "range": [
                            critical_threshold,
                            maximum
                        ],
                        "color": "#743C31"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": COLORS["critical"],
                        "width": 4
                    },
                    "value": critical_threshold
                }
            }
        )
    )

    return style_figure(
        fig,
        "Prediction drift / PSI",
        350
    )


def monitoring_timeline(history):

    if not history:

        return empty_chart(
            "Monitoring timeline"
        )

    df = pd.DataFrame(history)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    df = df.sort_values("timestamp")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["total_alerts"],
            mode="lines+markers",
            name="Alerts",
            line={
                "color": COLORS["accent"],
                "width": 2
            },
            marker={
                "size": 10,
                "color": [
                    status_color(status)
                    for status in df["overall_status"]
                ],
                "line": {
                    "color": COLORS["surface"],
                    "width": 2
                }
            },
            fill="tozeroy",
            fillcolor="rgba(213,245,104,0.06)",
            customdata=df[
                ["scenario", "overall_status"]
            ].values,
            hovertemplate=(
                "Scenario: %{customdata[0]}"
                "<br>Status: %{customdata[1]}"
                "<br>Alerts: %{y}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        yaxis_title="Alerts per run",
        xaxis_title="Monitoring time (UTC)",
        showlegend=False
    )

    return style_figure(
        fig,
        "Monitoring activity",
        360
    )


def baseline_radar(metrics):

    names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    labels = [
        name.replace("_", " ").upper()
        for name in names
    ]

    values = [
        metrics.get(name, 0)
        for name in names
    ]

    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(213,245,104,0.12)",
            line={
                "color": COLORS["accent"],
                "width": 3
            },
            marker={
                "size": 7
            },
            hovertemplate=(
                "%{theta}: %{r:.2%}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        polar={
            "bgcolor": COLORS["surface"],
            "radialaxis": {
                "visible": True,
                "range": [0, 1],
                "tickformat": ".0%",
                "gridcolor": COLORS["border"]
            },
            "angularaxis": {
                "gridcolor": COLORS["border"]
            }
        },
        showlegend=False
    )

    return style_figure(
        fig,
        "Baseline performance fingerprint",
        390
    )
