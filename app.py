from __future__ import annotations

import io
import pandas as pd
import streamlit as st

from cleaner import (
    CleaningConfig,
    clean_dataset,
    decrypt_fernet_columns,
    generate_ai_cleaning_plan,
    profile_dataframe,
)

st.set_page_config(
    page_title="Broomy — AI Data Cleaning Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Fonts & Attractive UI Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

    /* Global Font */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }

    code, pre, .stCodeBlock {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Hero Banner */
    .broomy-hero {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #EC4899 100%);
        padding: 1.75rem 2rem;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 32px rgba(79, 70, 229, 0.22);
    }
    .broomy-hero h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        color: #FFFFFF !important;
    }
    .broomy-hero p {
        margin: 0.45rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
        font-weight: 400;
    }
    .broomy-badge {
        display: inline-block;
        margin-top: 0.85rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(6px);
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    /* Styled Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.08) 0%, rgba(124, 58, 237, 0.04) 100%);
        border: 1px solid rgba(99, 102, 241, 0.22);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
    }
    div[data-testid="stMetric"] label {
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.06em;
        opacity: 0.78;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.9rem;
        font-weight: 700;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(99, 102, 241, 0.16);
    }
    section[data-testid="stSidebar"] h2 {
        font-size: 1.08rem;
        color: #6366F1;
        margin-top: 0.5rem;
    }

    /* File Uploader Card */
    div[data-testid="stFileUploader"] {
        border: 2px dashed rgba(99, 102, 241, 0.45);
        border-radius: 14px;
        padding: 0.75rem;
        background: rgba(99, 102, 241, 0.04);
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.5rem 1rem;
    }

    /* Buttons & Downloads */
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
        border: none;
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        color: #FFFFFF;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(79, 70, 229, 0.35);
        color: #FFFFFF;
    }

    /* Cleaning Log Items */
    .log-item {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        padding: 0.45rem 0.75rem;
        margin-bottom: 0.35rem;
        border-radius: 8px;
        background: rgba(99, 102, 241, 0.08);
        border-left: 3px solid #6366F1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero Header ---
st.markdown(
    """
    <div class="broomy-hero">
        <h1>🤖 Broomy AI Data Cleaning Agent</h1>
        <p>Upload a CSV or Excel file to detect nulls, remove duplicates, normalize text &amp; numbers, and standardize dates — while keeping sensitive columns protected.</p>
        <span class="broomy-badge">Privacy-First • Protected Columns • In-Memory Fernet Decryption</span>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Drop your CSV or Excel dataset here",
    type=["csv", "xlsx", "xls"],
)

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("## ✨ Cleaning Rules")
    standardize_columns = st.checkbox("Snake_case column names", value=True)
    drop_duplicates = st.checkbox("Delete duplicate rows", value=True)
    lowercase_text = st.checkbox("Lowercase text values", value=True)
    trim_whitespace = st.checkbox("Trim extra whitespace", value=True)
    clean_numbers = st.checkbox("Fix numbers (strip currency/units)", value=True)
    parse_dates = st.checkbox("Fix & standardize dates/times", value=True)

    missing_numeric_strategy = st.selectbox(
        "Missing numeric strategy",
        options=["median", "mean", "zero", "drop"],
        index=0,
    )
    missing_text_strategy = st.selectbox(
        "Missing text strategy",
        options=["unknown", "mode", "drop"],
        index=0,
    )
    custom_dates_raw = st.text_input(
        "Force date columns (comma-separated)",
        placeholder="e.g. date_added, release_date",
    )
    user_instruction = st.text_area(
        "Optional AI instruction",
        placeholder="e.g. Keep dates as YYYY-MM-DD and flag anomalies",
    )

    st.divider()
    st.markdown("## 🔒 Encryption & Privacy")
    protected_raw = st.text_input(
        "Protected / encrypted columns (skip cleaning)",
        placeholder="e.g. ssn_enc, api_token",
    )
    enable_decrypt = st.checkbox("Decrypt Fernet columns before cleaning", value=False)
    decrypt_cols_raw = st.text_input(
        "Columns to decrypt",
        placeholder="e.g. email_enc, phone_enc",
        disabled=not enable_decrypt,
    )
    fernet_key = st.text_input(
        "Fernet key (in-memory only)",
        type="password",
        disabled=not enable_decrypt,
    )

# --- Main Processing Pipeline ---
if uploaded_file is not None:
    if uploaded_file.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        df_raw = pd.read_excel(uploaded_file)

    protected_columns = [c.strip() for c in protected_raw.split(",") if c.strip()]

    # 1. Optional in-memory Fernet decryption (before profiling & cleaning)
    decrypt_logs: list[str] = []
    df_to_process = df_raw
    if enable_decrypt:
        decrypt_cols = [c.strip() for c in decrypt_cols_raw.split(",") if c.strip()]
        df_to_process, decrypt_logs = decrypt_fernet_columns(
            df_to_process, decrypt_cols, fernet_key
        )

    # 2. Profile (masking protected columns so they aren't sent to Gemini)
    profile = profile_dataframe(df_to_process, protected_columns=protected_columns)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", profile["rows"])
    col2.metric("Columns", profile["columns"])
    col3.metric("Duplicates", profile["duplicate_rows"])
    col4.metric("Total Missing", sum(profile["missing_by_col"].values()))

    st.write("")
    with st.expander("🤖 AI Cleaning Plan", expanded=True):
        if st.button("✨ Generate AI Plan"):
            st.session_state["ai_plan"] = generate_ai_cleaning_plan(profile, user_instruction)
        if "ai_plan" in st.session_state:
            st.markdown(st.session_state["ai_plan"])

    # 3. Clean dataset
    config = CleaningConfig(
        standardize_columns=standardize_columns,
        drop_duplicates=drop_duplicates,
        lowercase_text=lowercase_text,
        trim_whitespace=trim_whitespace,
        clean_numbers=clean_numbers,
        parse_dates=parse_dates,
        missing_numeric_strategy=missing_numeric_strategy,
        missing_text_strategy=missing_text_strategy,
        custom_date_columns=[c.strip() for c in custom_dates_raw.split(",") if c.strip()],
        protected_columns=protected_columns,
    )

    df_clean, logs = clean_dataset(df_to_process, config)
    all_logs = decrypt_logs + logs

    st.write("")
    tab_before, tab_after, tab_log = st.tabs(
        ["📄 Before (Raw)", "✨ After (Cleaned)", "📋 Cleaning Log"]
    )
    with tab_before:
        st.dataframe(df_raw.head(100), use_container_width=True)
    with tab_after:
        st.dataframe(df_clean.head(100), use_container_width=True)
    with tab_log:
        for item in all_logs:
            st.markdown(f'<div class="log-item">{item}</div>', unsafe_allow_html=True)

    # --- Download Bar ---
    st.divider()
    dl1, dl2 = st.columns(2)

    with dl1:
        csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Cleaned CSV",
            data=csv_bytes,
            file_name=f"cleaned_{uploaded_file.name.rsplit('.', 1)[0]}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with dl2:
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            df_clean.to_excel(writer, index=False, sheet_name="cleaned_data")
        st.download_button(
            label="⬇️ Download Cleaned Excel",
            data=excel_buffer.getvalue(),
            file_name=f"cleaned_{uploaded_file.name.rsplit('.', 1)[0]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
