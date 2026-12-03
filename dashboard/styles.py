import streamlit as st


COLORS = {
    "background": "#151916",
    "surface": "#222923",
    "surface_light": "#2B342C",
    "accent": "#D5F568",
    "text": "#F1EFE5",
    "muted": "#98A497",
    "critical": "#FF785A",
    "warning": "#E8B85C",
    "stable": "#A8D878",
    "border": "#394139"
}


def apply_styles():

    st.markdown("""
    <style>

    :root {
        --background: #151916;
        --surface: #222923;
        --accent: #D5F568;
        --text: #F1EFE5;
        --muted: #98A497;
        --border: #394139;
    }

    .stApp {
        background-color: var(--background);
        color: var(--text);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
    }

    [data-testid="stSidebar"] {
        background-color: #1B211C;
        border-right: 1px solid var(--border);
    }

    [data-testid="stHeader"] {
        background: rgba(21, 25, 22, 0.95);
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    h1, h2, h3 {
        color: var(--text);
        letter-spacing: -0.045em;
        font-weight: 650;
    }

    .dg-brand {
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -2px;
        color: var(--text);
    }

    .dg-brand span {
        color: var(--accent);
    }

    .dg-eyebrow {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 2.4px;
        text-transform: uppercase;
        color: var(--muted);
    }

    .dg-hero {
        position: relative;
        overflow: hidden;
        padding: 38px;
        border-radius: 18px;
        background: #D5F568;
        color: #151916;
        margin-bottom: 22px;
    }

    .dg-hero::after {
        content: "";
        position: absolute;
        width: 280px;
        height: 280px;
        right: -70px;
        top: -80px;
        border: 35px solid rgba(21,25,22,0.07);
        border-radius: 50%;
        pointer-events: none;
    }

    .dg-hero-label {
        font-size: 10px;
        letter-spacing: 2.5px;
        font-weight: 800;
        color: #405021;
    }

    .dg-hero-title {
        font-size: clamp(32px, 4vw, 58px);
        font-weight: 800;
        line-height: 1.02;
        letter-spacing: -3px;
        margin: 18px 0;
        max-width: 850px;
    }

    .dg-hero-description {
        font-size: 15px;
        line-height: 1.7;
        color: #35411D;
        max-width: 650px;
    }

    .dg-hero-footer {
        margin-top: 25px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        color: #35411D;
    }

    .dg-metric {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px;
        min-height: 145px;
        margin-bottom: 10px;
        transition: transform 0.2s ease;
    }

    .dg-metric:hover {
        transform: translateY(-3px);
        border-color: var(--accent);
    }

    .dg-metric-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.8px;
        color: var(--muted);
        text-transform: uppercase;
    }

    .dg-metric-value {
        font-size: clamp(28px, 3vw, 42px);
        font-weight: 750;
        letter-spacing: -2px;
        line-height: 1.3;
        margin: 10px 0 4px;
        font-variant-numeric: tabular-nums;
    }

    .dg-metric-caption {
        font-size: 12px;
        color: var(--muted);
    }

    .dg-section {
        border-bottom: 1px solid var(--border);
        padding: 15px 0 12px;
        margin: 22px 0 18px;
    }

    .dg-section-index {
        color: var(--accent);
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 700;
    }

    .dg-section-title {
        color: var(--text);
        font-size: 25px;
        letter-spacing: -1px;
        font-weight: 650;
        margin-top: 4px;
    }

    .dg-section-description {
        color: var(--muted);
        font-size: 13px;
        margin-top: 5px;
    }

    .dg-incident {
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 4px solid;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .dg-incident-type {
        font-size: 10px;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        font-weight: 700;
    }

    .dg-incident-message {
        font-size: 15px;
        color: var(--text);
        font-weight: 600;
        margin: 9px 0;
    }

    .dg-incident-recommendation {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.6;
    }

    .dg-status {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 5px;
        font-size: 10px;
        letter-spacing: 1px;
        font-weight: 700;
        text-transform: uppercase;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 650;
        min-height: 42px;
        border: 1px solid var(--border);
        transition: all 0.2s ease;
    }

    .stButton > button[kind="primary"] {
        background: var(--accent);
        color: #151916;
        border-color: var(--accent);
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: var(--accent);
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stPlotlyChart"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        border-bottom: 1px solid var(--border);
    }

    .stTabs [data-baseweb="tab"] {
        padding: 12px 18px;
        font-size: 13px;
        font-weight: 600;
    }

    .dg-footer {
        border-top: 1px solid var(--border);
        margin-top: 40px;
        padding-top: 18px;
        color: var(--muted);
        font-size: 10px;
        letter-spacing: 1.5px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .dg-hero {
            padding: 24px;
        }

        .dg-hero-title {
            letter-spacing: -1.5px;
        }
    }

    </style>
    """, unsafe_allow_html=True)
