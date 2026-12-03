from html import escape

import streamlit as st

from dashboard.styles import COLORS


def safe(value):

    return escape(str(value))


def status_color(status):

    return {
        "stable": COLORS["stable"],
        "healthy": COLORS["stable"],
        "completed": COLORS["stable"],
        "warning": COLORS["warning"],
        "critical": COLORS["critical"],
        "blocked": COLORS["critical"],
        "unavailable": COLORS["muted"]
    }.get(
        str(status).lower(),
        COLORS["muted"]
    )


def brand():

    st.markdown("""
        <div class="dg-brand">
            driftguard<span>.</span>AI
        </div>
        <div class="dg-eyebrow">
            ML Observability Platform
        </div>
    """, unsafe_allow_html=True)


def hero(model_name, version):

    st.markdown(f"""
        <div class="dg-hero">
            <div class="dg-hero-label">
                MODEL INTELLIGENCE / 001
            </div>
            <div class="dg-hero-title">
                Trust your model.<br>
                Verify its behaviour.
            </div>
            <div class="dg-hero-description">
                Continuous visibility into model reliability,
                distribution shifts and production data quality.
                Detect silent failures before they become
                expensive decisions.
            </div>
            <div class="dg-hero-footer">
                {safe(model_name.replace("_", " ").upper())}
                &nbsp; / &nbsp;
                VERSION {safe(version)}
            </div>
        </div>
    """, unsafe_allow_html=True)


def metric_card(
    label,
    value,
    caption="",
    color=None
):

    color = color or COLORS["text"]

    st.markdown(f"""
        <div class="dg-metric">
            <div class="dg-metric-label">
                {safe(label)}
            </div>
            <div class="dg-metric-value"
                 style="color:{safe(color)}">
                {safe(value)}
            </div>
            <div class="dg-metric-caption">
                {safe(caption)}
            </div>
        </div>
    """, unsafe_allow_html=True)


def section_header(
    index,
    title,
    description=""
):

    st.markdown(f"""
        <div class="dg-section">
            <div class="dg-section-index">
                {safe(index)}
            </div>
            <div class="dg-section-title">
                {safe(title)}
            </div>
            <div class="dg-section-description">
                {safe(description)}
            </div>
        </div>
    """, unsafe_allow_html=True)


def status_badge(status):

    color = status_color(status)

    st.markdown(f"""
        <span class="dg-status"
              style="color:{color};
                     background:{color}18;
                     border:1px solid {color}55;">
            {safe(status)}
        </span>
    """, unsafe_allow_html=True)


def incident_card(alert):

    severity = alert.get(
        "severity",
        "unavailable"
    )

    color = status_color(severity)

    alert_type = alert.get(
        "alert_type",
        "monitoring alert"
    ).replace("_", " ")

    st.markdown(f"""
        <div class="dg-incident"
             style="border-left-color:{color}">
            <div class="dg-incident-type"
                 style="color:{color}">
                {safe(severity)}
                /
                {safe(alert_type)}
            </div>
            <div class="dg-incident-message">
                {safe(alert.get("message", ""))}
            </div>
            <div class="dg-incident-recommendation">
                {safe(alert.get("recommendation", ""))}
            </div>
            <div class="dg-metric-caption"
                 style="margin-top:10px">
                {safe(alert.get("timestamp", ""))}
            </div>
        </div>
    """, unsafe_allow_html=True)


def footer():

    st.markdown("""
        <div class="dg-footer">
            DRIFTGUARD AI &nbsp; / &nbsp;
            MODEL OBSERVABILITY SYSTEM &nbsp; / &nbsp;
            V1.0.0
        </div>
    """, unsafe_allow_html=True)
