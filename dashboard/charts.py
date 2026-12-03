import pandas as pd
import plotly.graph_objects as go

from dashboard.styles import COLORS
from dashboard.components import status_color


def style_figure(fig, title, height=380):
    fig.update_layout(
        title={"text": title, "x": 0.04, "xanchor": "left",
               "font": {"size": 18, "color": COLORS["text"]}},
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={"family": "Arial, sans-serif", "color": COLORS["text"], "size": 12},
        height=height,
        autosize=True,
        margin={"l": 45, "r": 40, "t": 85, "b": 75, "autoexpand": True},
        hoverlabel={"bgcolor": COLORS["surface_light"],
                    "font_color": COLORS["text"], "bordercolor": COLORS["border"]},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom",
                "x": 1, "xanchor": "right",
                "font": {"size": 11, "color": COLORS["text"]}}
    )
    fig.update_xaxes(
        gridcolor=COLORS["border"], zerolinecolor=COLORS["border"],
        automargin=True, title_standoff=18,
        tickfont={"size": 11, "color": COLORS["muted"]}
    )
    fig.update_yaxes(
        gridcolor=COLORS["border"], zerolinecolor=COLORS["border"],
        automargin=True, title_standoff=14,
        tickfont={"size": 11, "color": COLORS["muted"]}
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
        return empty_chart("Feature drift intelligence", "Feature drift results unavailable")

    df = pd.DataFrame(feature_results)
    if not {"psi", "feature", "severity"}.issubset(df.columns):
        return empty_chart("Feature drift intelligence")

    df["psi"] = pd.to_numeric(df["psi"], errors="coerce")
    df = df[df["psi"].notna() & df["psi"].ge(0) & df["psi"].lt(float("inf"))]
    df = df.sort_values("psi", ascending=False, kind="stable")
    if df.empty:
        return empty_chart("Feature drift intelligence")

    features = df["feature"].astype(str).tolist()
    values = df["psi"].tolist()
    severities = df["severity"].astype(str).str.lower().tolist()
    maximum = max(max(values), critical_threshold, 1e-9)
    fig = go.Figure()

    # A shared linear scale and a separate, aligned PSI value column.
    fig.add_trace(go.Bar(
        x=[maximum] * len(features), y=features,
        orientation="h", marker_color=COLORS["surface_light"],
        width=0.55, hoverinfo="skip", showlegend=False
    ))
    fig.add_trace(go.Bar(
        x=values, y=features, orientation="h", width=0.55,
        marker_color=[status_color(s) for s in severities],
        customdata=severities, showlegend=False,
        hovertemplate="%{y}<br>PSI: %{x:.4f}<br>Severity: %{customdata}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=[maximum * 1.12] * len(features), y=features,
        mode="text", text=[f"{v:.4f}" for v in values],
        textposition="middle right", textfont={"color": COLORS["text"], "size": 12},
        hoverinfo="skip", showlegend=False, cliponaxis=False
    ))

    # Legend entries use the engine's severity colours, without crossing bars.
    for severity, label in [
        ("stable", f"Stable: < {warning_threshold:g}"),
        ("warning", f"Warning: {warning_threshold:g} to < {critical_threshold:g}"),
        ("critical", f"Critical: ≥ {critical_threshold:g}")
    ]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=label,
            marker={"color": status_color(severity), "size": 10, "symbol": "square"},
            hoverinfo="skip", showlegend=True
        ))

    fig = style_figure(fig, "Feature drift intelligence", max(460, len(features) * 32 + 155))
    fig.update_layout(
        barmode="overlay", showlegend=True,
        margin={"l": 145, "r": 30, "t": 115, "b": 65},
        legend={"orientation": "h", "x": 0, "xanchor": "left", "y": 1.025,
                "yanchor": "bottom", "itemclick": False, "itemdoubleclick": False,
                "font": {"size": 11, "color": COLORS["text"]}}
    )
    fig.update_xaxes(
        range=[0, maximum * 1.38], showgrid=False, zeroline=False,
        showticklabels=False, ticks="", title_text="PSI · common linear scale"
    )
    fig.update_yaxes(
        categoryorder="array", categoryarray=features, autorange="reversed",
        showgrid=False, zeroline=False, tickfont={"size": 12, "color": COLORS["text"]}
    )
    return fig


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
            marker_color="#91B8AC",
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

    fig = style_figure(fig, "Monitoring activity", 420)
    fig.update_xaxes(
        tickangle=-25, nticks=6,
        tickformat="%d %b<br>%H:%M",
        hoverformat="%d %b %Y, %H:%M:%S",
        title_standoff=20
    )
    fig.update_yaxes(rangemode="tozero", tickformat="d", dtick=1)
    fig.update_layout(margin={"l": 60, "r": 35, "t": 75, "b": 100})
    return fig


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
