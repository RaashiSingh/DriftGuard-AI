import json
import sys

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:

    sys.path.insert(0, str(ROOT_DIR))


from dashboard import api_client as api

from dashboard.styles import (
    apply_styles,
    COLORS
)

from dashboard.components import (
    brand,
    hero,
    metric_card,
    section_header,
    status_badge,
    status_color,
    incident_card,
    footer
)

from dashboard.charts import (
    status_donut,
    alert_distribution,
    feature_drift_chart,
    performance_chart,
    prediction_gauge,
    monitoring_timeline,
    baseline_radar
)


st.set_page_config(
    page_title="DriftGuard AI | ML Observability",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()


if "latest_report" not in st.session_state:

    st.session_state.latest_report = None

if "production_report" not in st.session_state:

    st.session_state.production_report = None


def format_number(value, decimals=4):

    if value is None:

        return "N/A"

    try:

        return f"{float(value):.{decimals}f}"

    except (TypeError, ValueError):

        return str(value)


def display_chart(fig, key):

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        key=key,
        config={
            "displaylogo": False,
            "responsive": True
        }
    )


def display_table(data):

    if not data:

        st.info("No records available.")

        return

    df = pd.DataFrame(data)

    for column in df.columns:

        df[column] = df[column].map(
            lambda value: json.dumps(value)
            if isinstance(value, (dict, list))
            else value
        )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def report_downloads(report, prefix):

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Export full report / JSON",
            data=json.dumps(
                report,
                indent=2
            ),
            file_name=(
                f"driftguard_{report['run_id']}.json"
            ),
            mime="application/json",
            key=f"{prefix}_json"
        )

    with col2:

        features = report.get(
            "data_drift", {}
        ).get(
            "feature_results", []
        )

        if features:

            st.download_button(
                "Export feature analysis / CSV",
                data=pd.DataFrame(
                    features
                ).to_csv(index=False),
                file_name="feature_drift_report.csv",
                mime="text/csv",
                key=f"{prefix}_csv"
            )


def render_report(report, prefix):

    overall = report.get(
        "overall_status",
        "unavailable"
    )

    data_drift = report.get(
        "data_drift", {}
    )

    prediction = report.get(
        "prediction_drift", {}
    )

    performance = report.get(
        "performance", {}
    )

    quality = report.get(
        "data_quality", {}
    )

    settings = model_info.get(
        "monitoring_config", {}
    )

    warning_threshold = settings.get(
        "psi_warning_threshold", 0.10
    )

    critical_threshold = settings.get(
        "psi_critical_threshold", 0.25
    )

    section_header(
        "ANALYSIS / RESULTS",
        "Monitoring intelligence",
        f"Run ID: {report['run_id']}"
    )

    cols = st.columns(4)

    with cols[0]:

        metric_card(
            "Overall status",
            overall.upper(),
            "Combined monitoring verdict",
            status_color(overall)
        )

    with cols[1]:

        metric_card(
            "Batch size",
            report["batch_size"],
            "Incoming records"
        )

    with cols[2]:

        metric_card(
            "Drifted features",
            data_drift.get(
                "drifted_feature_count",
                "N/A"
            ),
            "Feature distribution shifts"
        )

    with cols[3]:

        metric_card(
            "Prediction PSI",
            format_number(
                prediction.get("psi")
            ),
            "Prediction distribution shift",
            status_color(
                prediction.get("severity")
            )
        )

    st.caption(
        "Processing status: "
        + report.get(
            "processing_status",
            "unknown"
        ).upper()
    )

    recommendation = report.get(
        "recommendation", ""
    )

    if overall == "critical":

        st.error(recommendation)

    elif overall == "warning":

        st.warning(recommendation)

    else:

        st.success(recommendation)

    if report.get(
        "processing_status"
    ) == "blocked":

        st.error(
            report.get(
                "processing_reason",
                "Input processing blocked."
            )
        )

    tabs = st.tabs([
        "Feature intelligence",
        "Prediction intelligence",
        "Model performance",
        "Data integrity",
        "Incidents",
        "Raw report"
    ])

    with tabs[0]:

        feature_results = data_drift.get(
            "feature_results", []
        )

        if feature_results:

            display_chart(
                feature_drift_chart(
                    feature_results,
                    warning_threshold,
                    critical_threshold
                ),
                f"{prefix}_features"
            )

            st.caption(
                "PSI measures changes in "
                "feature distributions."
            )

            display_table(feature_results)

        else:

            st.info(
                "Feature drift analysis unavailable "
                "for this batch."
            )

    with tabs[1]:

        left, right = st.columns([1, 1])

        with left:

            display_chart(
                prediction_gauge(
                    prediction.get("psi"),
                    warning_threshold,
                    critical_threshold
                ),
                f"{prefix}_prediction"
            )

        with right:

            st.subheader(
                "Prediction diagnostics"
            )

            status_badge(
                prediction.get(
                    "severity",
                    "unavailable"
                )
            )

            scalar_values = {
                key: value
                for key, value in prediction.items()
                if not isinstance(
                    value,
                    (dict, list)
                )
            }

            if scalar_values:

                display_table([
                    {
                        "Diagnostic": key.replace(
                            "_", " "
                        ),
                        "Value": str(value)
                    }
                    for key, value
                    in scalar_values.items()
                ])

            st.caption(
                "Prediction drift indicates a "
                "distribution change. It does not "
                "independently prove accuracy loss."
            )

        with st.expander(
            "Complete prediction diagnostics"
        ):

            st.json(prediction)

    with tabs[2]:

        status_badge(
            performance.get(
                "status",
                "unavailable"
            )
        )

        if performance.get("metrics"):

            display_chart(
                performance_chart(performance),
                f"{prefix}_performance"
            )

            display_table([
                {
                    "metric": name,
                    **values
                }
                for name, values
                in performance["metrics"].items()
            ])

        else:

            st.info(
                performance.get(
                    "reason",
                    "Performance metrics unavailable."
                )
            )

    with tabs[3]:

        status_badge(
            quality.get(
                "status",
                "unavailable"
            )
        )

        issues = quality.get(
            "issues", []
        )

        if issues:

            display_table(issues)

        else:

            st.info(
                "No data quality issues reported."
            )

        with st.expander(
            "Complete data quality diagnostics"
        ):

            st.json(quality)

    with tabs[4]:

        alerts = report.get(
            "alerts", []
        )

        if not alerts:

            st.success(
                "No alerts generated for this run."
            )

        for alert in alerts:

            incident_card(alert)

    with tabs[5]:

        st.json(report)

    report_downloads(report, prefix)


# -------------------------------------------------
# API CONNECTION
# -------------------------------------------------

try:

    health = api.get_health()

    model_info = api.get_model()

except api.APIError as error:

    brand()

    st.error(str(error))

    st.code(
        "python -m uvicorn backend.main:app "
        "--host 127.0.0.1 --port 8000",
        language="powershell"
    )

    if st.button("Retry connection"):

        st.rerun()

    st.stop()


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

with st.sidebar:

    brand()

    st.markdown("---")

    st.caption("WORKSPACE / MONITORING")

    page = st.radio(
        "Navigation",
        [
            "01  Command Centre",
            "02  Drift Laboratory",
            "03  Incident Centre",
            "04  Monitoring Timeline",
            "05  Production Monitor",
            "06  Model Registry"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("SYSTEM CONNECTION")

    status_badge(health["status"])

    st.caption(
        "Database: "
        + health["database_status"]
    )

    st.caption(
        "API: 127.0.0.1:8000"
    )

    st.markdown("---")

    st.caption("ACTIVE MODEL")

    st.markdown(
        "**"
        + model_info["model_name"]
        .replace("_", " ")
        .title()
        + "**"
    )

    st.caption(
        "Version "
        + model_info["model_version"]
    )

    st.caption(
        f"{model_info['feature_count']} monitored features"
    )

    if st.button(
        "Refresh workspace",
        use_container_width=True
    ):

        st.rerun()

    st.markdown("---")

    st.caption(
        "DRIFTGUARD AI / V1.0.0"
    )


# -------------------------------------------------
# PAGE 01 - COMMAND CENTRE
# -------------------------------------------------

def command_centre():

    summary = api.get_summary()

    history = api.get_history(
        limit=100
    )["runs"]

    alerts = api.get_alerts(
        limit=100
    )["alerts"]

    metrics = model_info[
        "reference_metrics"
    ]

    hero(
        model_info["model_name"],
        model_info["model_version"]
    )

    cols = st.columns(4)

    with cols[0]:

        metric_card(
            "Reference ROC-AUC",
            f"{metrics['roc_auc']:.2%}",
            "Baseline discrimination",
            COLORS["accent"]
        )

    with cols[1]:

        metric_card(
            "Monitoring coverage",
            model_info["feature_count"],
            "Input features monitored"
        )

    with cols[2]:

        metric_card(
            "Critical alerts",
            summary["critical_alerts"],
            "All stored monitoring runs",
            COLORS["critical"]
        )

    with cols[3]:

        metric_card(
            "Monitoring runs",
            summary["total_runs"],
            "Total persisted analyses"
        )

    section_header(
        "01 / SYSTEM PULSE",
        "Observability command centre",
        "Monitor system activity and incident patterns."
    )

    left, right = st.columns([1, 1.4])

    with left:

        display_chart(
            status_donut(
                summary["status_distribution"]
            ),
            "overview_donut"
        )

    with right:

        display_chart(
            alert_distribution(alerts),
            "overview_alerts"
        )

        st.caption(
            "Incident composition uses up to "
            "100 most recent alerts."
        )

    display_chart(
        monitoring_timeline(history),
        "overview_timeline"
    )

    section_header(
        "02 / INCIDENT FEED",
        "Recent monitoring alerts",
        "Latest events requiring investigation."
    )

    if not alerts:

        st.success("No alerts recorded.")

    for alert in alerts[:4]:

        incident_card(alert)

    st.caption(
        "Historical results include deliberately "
        "introduced drift and corrupted-data simulations."
    )


# -------------------------------------------------
# PAGE 02 - DRIFT LABORATORY
# -------------------------------------------------

def drift_laboratory():

    section_header(
        "02 / EXPERIMENTAL WORKSPACE",
        "Drift laboratory",
        "Simulate production changes and inspect "
        "the monitoring engine's response."
    )

    scenarios = api.get_scenarios()[
        "scenarios"
    ]

    scenario_map = {
        item["name"]: item
        for item in scenarios
    }

    with st.container(border=True):

        left, right = st.columns([1.4, 1])

        with left:

            scenario = st.selectbox(
                "Production scenario",
                list(scenario_map.keys()),
                format_func=lambda value:
                    value.replace(
                        "_", " "
                    ).title()
            )

            st.caption(
                scenario_map[scenario].get(
                    "description", ""
                )
            )

            affected = scenario_map[
                scenario
            ].get(
                "affected_features", []
            )

            if affected:

                st.caption(
                    "Affected features: "
                    + ", ".join(
                        map(str, affected)
                    )
                )

            batch_size = st.slider(
                "Incoming batch size",
                min_value=100,
                max_value=1400,
                value=500,
                step=50
            )

        with right:

            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=4294967295,
                value=42,
                step=1
            )

            persist = st.checkbox(
                "Save run to monitoring history",
                value=True
            )

            st.caption(
                "Simulation uses the held-out "
                "production dataset."
            )

            run_button = st.button(
                "Execute monitoring simulation",
                type="primary",
                use_container_width=True
            )

    if run_button:

        with st.spinner(
            "Analysing production distributions..."
        ):

            st.session_state.latest_report = (
                api.run_simulation(
                    scenario=scenario,
                    batch_size=batch_size,
                    seed=int(seed),
                    persist=persist
                )
            )

    if st.session_state.latest_report:

        st.caption(
            "Displayed report: "
            + st.session_state.latest_report[
                "scenario"
            ].replace("_", " ").title()
        )

        render_report(
            st.session_state.latest_report,
            "simulation"
        )

    else:

        st.info(
            "Select a scenario and execute "
            "a monitoring simulation."
        )


# -------------------------------------------------
# PAGE 03 - INCIDENT CENTRE
# -------------------------------------------------

def incident_centre():

    section_header(
        "03 / INCIDENT MANAGEMENT",
        "Incident centre",
        "Investigate critical and warning events."
    )

    summary = api.get_summary()

    cols = st.columns(3)

    with cols[0]:

        metric_card(
            "Total alerts",
            summary["total_alerts"],
            "All recorded events"
        )

    with cols[1]:

        metric_card(
            "Critical",
            summary["critical_alerts"],
            "High-severity alerts",
            COLORS["critical"]
        )

    with cols[2]:

        metric_card(
            "Warnings",
            summary["warning_alerts"],
            "Investigation recommended",
            COLORS["warning"]
        )

    left, right = st.columns(2)

    with left:

        severity = st.selectbox(
            "Filter severity",
            ["All", "Critical", "Warning"]
        )

    with right:

        limit = st.selectbox(
            "Maximum records",
            [25, 50, 100, 250],
            index=1
        )

    alerts = api.get_alerts(
        limit=limit,
        severity=(
            None
            if severity == "All"
            else severity.lower()
        )
    )["alerts"]

    search = st.text_input(
        "Search alerts",
        placeholder=(
            "Search by feature, message or type"
        )
    )

    if search:

        alerts = [
            alert
            for alert in alerts
            if search.lower() in (
                str(alert.get("feature", ""))
                + " "
                + str(alert.get("message", ""))
                + " "
                + str(alert.get("alert_type", ""))
            ).lower()
        ]

    st.caption(
        f"{len(alerts)} matching incidents"
    )

    if not alerts:

        st.info("No matching incidents.")

    else:

        st.download_button(
            "Export filtered incidents",
            pd.DataFrame(alerts).to_csv(
                index=False
            ),
            file_name="driftguard_incidents.csv",
            mime="text/csv"
        )

        for alert in alerts:

            incident_card(alert)


# -------------------------------------------------
# PAGE 04 - MONITORING TIMELINE
# -------------------------------------------------

def history_page():

    section_header(
        "04 / MONITORING ARCHIVE",
        "Monitoring timeline",
        "Explore stored monitoring runs and "
        "inspect historical model behaviour."
    )

    limit = st.selectbox(
        "History limit",
        [25, 50, 100, 250, 500],
        index=2
    )

    history = api.get_history(
        limit=limit
    )["runs"]

    if not history:

        st.info(
            "No monitoring runs have been saved."
        )

        return

    display_chart(
        monitoring_timeline(history),
        "history_timeline"
    )

    status = st.selectbox(
        "Filter monitoring status",
        [
            "All",
            "Stable",
            "Warning",
            "Critical"
        ]
    )

    filtered = [
        run
        for run in history
        if status == "All"
        or run["overall_status"] == status.lower()
    ]

    if not filtered:

        st.info("No matching monitoring runs.")

        return

    display_table(filtered)

    st.download_button(
        "Export monitoring history",
        pd.DataFrame(filtered).to_csv(
            index=False
        ),
        file_name="monitoring_history.csv",
        mime="text/csv"
    )

    section_header(
        "RUN INSPECTOR",
        "Inspect individual monitoring run"
    )

    run_map = {
        run["run_id"]: run
        for run in filtered
    }

    selected_id = st.selectbox(
        "Select monitoring run",
        list(run_map.keys()),
        format_func=lambda run_id: (
            run_map[run_id]["scenario"]
            .replace("_", " ").title()
            + " | "
            + run_map[run_id][
                "overall_status"
            ].upper()
            + " | "
            + run_map[run_id]["timestamp"][:19]
            + " | "
            + run_id[:8]
        )
    )

    if st.button(
        "Inspect selected run",
        type="primary"
    ):

        st.session_state.inspected_report = (
            api.get_run(selected_id)
        )

    inspected = st.session_state.get(
        "inspected_report"
    )

    if (
        inspected
        and inspected["run_id"] == selected_id
    ):

        render_report(
            inspected,
            "history_report"
        )


# -------------------------------------------------
# PAGE 05 - PRODUCTION MONITOR
# -------------------------------------------------

def production_monitor():

    section_header(
        "05 / PRODUCTION INGESTION",
        "Production monitor",
        "Upload an incoming production batch "
        "for automated monitoring."
    )

    features = (
        model_info["numerical_features"]
        + model_info["categorical_features"]
    )

    with st.expander(
        "Required production schema"
    ):

        display_table([
            {
                "Feature": feature,
                "Type": (
                    "Numerical"
                    if feature in model_info[
                        "numerical_features"
                    ]
                    else "Categorical"
                )
            }
            for feature in features
        ])

        st.caption(
            "Churn is optional. Without actual "
            "labels, performance monitoring "
            "will be unavailable."
        )

    st.download_button(
        "Download empty CSV template",
        pd.DataFrame(
            columns=features + ["Churn"]
        ).to_csv(index=False),
        file_name="production_template.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload production dataset",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

        except Exception as error:

            st.error(
                f"Unable to read CSV: {error}"
            )

            return

        left, right = st.columns(2)

        with left:

            metric_card(
                "Incoming records",
                len(df),
                "Uploaded production batch"
            )

        with right:

            metric_card(
                "Available columns",
                len(df.columns),
                "Uploaded dataset schema"
            )

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        missing = [
            feature
            for feature in features
            if feature not in df.columns
        ]

        if missing:

            st.warning(
                "Missing required features: "
                + ", ".join(missing)
            )

            st.caption(
                "The monitoring engine will "
                "validate and block invalid inputs."
            )

        if "Churn" not in df.columns:

            st.info(
                "Unlabelled batch detected. "
                "Data and prediction drift can "
                "still be monitored."
            )

        persist = st.checkbox(
            "Save production monitoring report",
            value=True
        )

        minimum = model_info.get(
            "monitoring_config", {}
        ).get(
            "min_batch_size", 100
        )

        valid_size = (
            minimum <= len(df) <= 10000
        )

        if not valid_size:

            st.warning(
                f"Upload between {minimum} "
                "and 10,000 records."
            )

        if st.button(
            "Analyse production batch",
            type="primary",
            disabled=not valid_size
        ):

            with st.spinner(
                "Validating and monitoring "
                "production data..."
            ):

                st.session_state.production_report = (
                    api.monitor_dataframe(
                        df,
                        persist=persist
                    )
                )

    if st.session_state.production_report:

        st.caption(
            "Most recently completed "
            "production analysis"
        )

        render_report(
            st.session_state.production_report,
            "production"
        )


# -------------------------------------------------
# PAGE 06 - MODEL REGISTRY
# -------------------------------------------------

def model_registry():

    section_header(
        "06 / MODEL INTELLIGENCE",
        "Model registry",
        "Inspect the active model and "
        "its reference performance."
    )

    metrics = model_info[
        "reference_metrics"
    ]

    cols = st.columns(3)

    with cols[0]:

        metric_card(
            "Active model",
            model_info["model_name"]
            .replace("_", " ").title(),
            "Selected ML classifier",
            COLORS["accent"]
        )

    with cols[1]:

        metric_card(
            "Reference samples",
            model_info["reference_samples"],
            "Baseline evaluation dataset"
        )

    with cols[2]:

        metric_card(
            "Model version",
            model_info["model_version"],
            "Active model artifact"
        )

    left, right = st.columns(2)

    with left:

        display_chart(
            baseline_radar(metrics),
            "registry_radar"
        )

    with right:

        st.subheader(
            "Reference performance"
        )

        for name in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc"
        ]:

            value = metrics.get(name)

            if value is not None:

                st.markdown(
                    f"**{name.replace('_', ' ').upper()}**"
                    f" — {value:.2%}"
                )

                st.progress(
                    min(
                        max(float(value), 0),
                        1
                    )
                )

    section_header(
        "MONITORING POLICY",
        "Detection thresholds"
    )

    display_table([
        {
            "Parameter": key,
            "Value": str(value)
        }
        for key, value in model_info[
            "monitoring_config"
        ].items()
    ])

    section_header(
        "FEATURE REGISTRY",
        "Monitored input features"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Numerical features")

        display_table([
            {"Feature": name}
            for name in model_info[
                "numerical_features"
            ]
        ])

    with right:

        st.subheader("Categorical features")

        display_table([
            {"Feature": name}
            for name in model_info[
                "categorical_features"
            ]
        ])

    with st.expander(
        "Complete model metadata"
    ):

        st.json(model_info)


# -------------------------------------------------
# APPLICATION ROUTING
# -------------------------------------------------

try:

    if page.startswith("01"):

        command_centre()

    elif page.startswith("02"):

        drift_laboratory()

    elif page.startswith("03"):

        incident_centre()

    elif page.startswith("04"):

        history_page()

    elif page.startswith("05"):

        production_monitor()

    elif page.startswith("06"):

        model_registry()

except api.APIError as error:

    st.error(str(error))


footer()
