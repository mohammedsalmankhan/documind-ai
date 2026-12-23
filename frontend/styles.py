
import streamlit as st


def apply_styles():

    st.markdown(
        """
        <style>

        /* ==============================
           GLOBAL APPLICATION
        ============================== */

        .stApp {
            background-color: #0E1117;
            color: #F1F5F9;
        }

        .block-container {
            max-width: 1200px;
            padding-top: 2.5rem;
            padding-bottom: 5rem;
        }

        /* ==============================
           SIDEBAR
        ============================== */

        [data-testid="stSidebar"] {
            background-color: #161B22;
            border-right: 1px solid #30363D;
        }

        /* ==============================
           APPLICATION BRANDING
        ============================== */

        .app-title {
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -1.5px;
            color: #F1F5F9;
            margin-bottom: 0.2rem;
        }

        .app-subtitle {
            font-size: 1rem;
            color: #94A3B8;
            margin-bottom: 1.5rem;
        }

        .brand-accent {
            color: #3B82F6;
        }

        /* ==============================
           METRIC CARDS
        ============================== */

        [data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 18px;
        }

        [data-testid="stMetricValue"] {
            font-weight: 700;
        }

        /* ==============================
           BUTTONS
        ============================== */

        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            min-height: 42px;
            transition: border-color 0.2s ease;
        }

        .stButton > button:hover {
            border-color: #60A5FA;
        }

        /* ==============================
           FILE UPLOADER
        ============================== */

        [data-testid="stFileUploaderDropzone"] {
            background-color: #0E1117;
            border: 1px dashed #475569;
            border-radius: 12px;
            padding: 16px;
        }

        /* ==============================
           CHAT INTERFACE
        ============================== */

        [data-testid="stChatMessage"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 12px;
        }

        [data-testid="stChatInput"] {
            border-radius: 12px;
        }

        /* ==============================
           SOURCE CITATION CARDS
        ============================== */

        .source-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-left: 3px solid #3B82F6;
            border-radius: 8px;
            padding: 14px;
            margin: 8px 0;
        }

        .source-title {
            color: #60A5FA;
            font-size: 0.9rem;
            font-weight: 600;
        }

        .source-meta {
            color: #94A3B8;
            font-size: 0.8rem;
            margin-top: 5px;
        }

        /* ==============================
           STATUS INDICATORS
        ============================== */

        .status-online {
            color: #22C55E;
            font-size: 0.85rem;
            font-weight: 600;
        }

        .status-offline {
            color: #EF4444;
            font-size: 0.85rem;
            font-weight: 600;
        }

        /* ==============================
           FOOTER
        ============================== */

        .app-footer {
            color: #64748B;
            font-size: 0.75rem;
            text-align: center;
            padding: 15px;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )
