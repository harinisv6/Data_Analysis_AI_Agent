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

st.set_page_config(page_title="AI Data Cleaning Agent", layout="wide")
st.title("🧹 AI Data Cleaning Agent")
st.caption("Upload a CSV or Excel file to detect nulls, remove duplicates, normalize text/numbers, and standardize dates.")

uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls"])

with st.sidebar:
    st.header("Cleaning Rules")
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
    st.header("Encryption & Privacy")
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

    with st.expander("🤖 AI Cleaning Plan", expanded=True):
        if st.button("Generate AI Plan"):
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

    tab_before, tab_after, tab_log = st.tabs(["Before (Raw)", "After (Cleaned)", "Cleaning Log"])
    with tab_before:
        st.dataframe(df_raw.head(100), use_container_width=True)
    with tab_after:
        st.dataframe(df_clean.head(100), use_container_width=True)
    with tab_log:
        for item in all_logs:
            st.write(f"- {item}")

    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=csv_bytes,
        file_name=f"cleaned_{uploaded_file.name.rsplit('.', 1)[0]}.csv",
        mime="text/csv",
    )

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df_clean.to_excel(writer, index=False, sheet_name="cleaned_data")
    st.download_button(
        label="⬇️ Download Cleaned Excel",
        data=excel_buffer.getvalue(),
        file_name=f"cleaned_{uploaded_file.name.rsplit('.', 1)[0]}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )