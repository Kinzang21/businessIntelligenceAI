"""Shared visual styling for the Tshong Kheyp dashboard."""

import streamlit as st


def apply_platform_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #E6EFFF;
            background-image:
                radial-gradient(ellipse at 92% 3%, rgba(100, 147, 245, 0.30), transparent 43%),
                radial-gradient(ellipse at 12% 90%, rgba(132, 170, 246, 0.24), transparent 48%),
                linear-gradient(145deg, #F5F8FF 0%, #E7F0FF 43%, #D5E5FC 100%);
            background-attachment: fixed;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #CFDDF4;
            background: linear-gradient(165deg, #EAF2FF 0%, #D9E7FC 100%);
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #FFFFFF 0%, #F0F5FF 100%);
            border: 1px solid #C8D9F5;
            border-radius: 16px;
            padding: 1rem 1.15rem;
            box-shadow: 0 5px 16px rgba(24, 57, 117, 0.09);
            box-sizing: border-box;
            min-width: 0;
            max-width: 100%;
            height: 100%;
        }
        [data-testid="stMetric"] > div,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricValue"] * {
            min-width: 0;
            max-width: 100%;
            white-space: normal !important;
            overflow-wrap: anywhere;
            text-overflow: clip !important;
            overflow: visible !important;
        }
        [data-testid="stMetricLabel"] {
            color: #415C87;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #173B80;
            font-weight: 700;
            font-size: clamp(1.25rem, 2.1vw, 2rem);
            line-height: 1.2;
        }
        [data-testid="stExpander"], [data-testid="stDataFrame"] {
            border: 1px solid #D2E0F6;
            border-radius: 12px;
            background: #FFFFFF;
        }
        [class*="st-key-overview_visual_"] {
            border: 1.5px solid #7599D8 !important;
            border-radius: 18px !important;
            background: linear-gradient(145deg, #FFFFFF 0%, #F3F7FF 100%);
            box-shadow: 0 5px 18px rgba(28, 64, 130, 0.11);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
            border-color: #ADC3EB;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #315FC7;
            color: #244CA9;
        }
        .tk-welcome {
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            padding: clamp(1.5rem, 4vw, 3rem);
            margin-bottom: 1.4rem;
            color: #FFFFFF;
            background: linear-gradient(115deg, #08265F 0%, #184596 55%, #426FDA 100%);
            box-shadow: 0 10px 28px rgba(25, 64, 142, 0.18);
        }
        .tk-welcome::after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -65px;
            top: -100px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 50%;
            box-shadow: 0 0 0 28px rgba(255,255,255,0.04),
                        0 0 0 58px rgba(255,255,255,0.035);
            pointer-events: none;
        }
        .tk-welcome .tk-eyebrow {
            color: #C8DAFF;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .tk-welcome h1 {
            color: #FFFFFF;
            font-size: clamp(2rem, 4vw, 3.1rem);
            line-height: 1.15;
            margin: 0.5rem 0;
            font-weight: 750;
        }
        .tk-welcome p {
            color: #E2EBFF;
            font-size: 1rem;
            max-width: 620px;
            margin: 0.65rem 0 0;
            line-height: 1.55;
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding-top: 1.5rem; }
            [data-testid="stMetric"] { padding: 0.75rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_overview_welcome() -> None:
    st.markdown(
        """
        <section class="tk-welcome">
            <div class="tk-eyebrow">Business Intelligence</div>
            <h1>Tshong Kheyp</h1>
            <p>AI-powered business analytics for Bhutanese businesses.
            Explore revenue, profit, products and business performance
            from your sales data.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
