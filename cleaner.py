from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from cryptography.fernet import Fernet, InvalidToken


NULL_TOKENS = {"", "na", "n/a", "nan", "none", "null", "unknown", "?", "-", "--"}


def _to_snake_case(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return cleaned or "column"


@dataclass
class CleaningConfig:
    standardize_columns: bool = True
    drop_duplicates: bool = True
    lowercase_text: bool = True
    trim_whitespace: bool = True
    clean_numbers: bool = True
    parse_dates: bool = True
    missing_numeric_strategy: str = "median"  # "median" | "mean" | "zero" | "drop"
    missing_text_strategy: str = "unknown"    # "unknown" | "mode" | "drop"
    date_output_format: str = "%Y-%m-%d"
    custom_date_columns: list[str] = field(default_factory=list)
    protected_columns: list[str] = field(default_factory=list)


def decrypt_fernet_columns(
    df: pd.DataFrame,
    columns: list[str],
    fernet_key: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Opt-in decryption for Fernet-encrypted string columns (in memory only)."""
    logs: list[str] = []
    out = df.copy()
    if not columns or not fernet_key.strip():
        return out, logs

    try:
        fernet = Fernet(fernet_key.strip().encode("utf-8"))
    except Exception as exc:
        return out, [f"Decryption skipped: invalid Fernet key ({exc})."]

    for col in columns:
        if col not in out.columns:
            logs.append(f"Decryption skipped: column '{col}' not found.")
            continue

        decrypted_vals: list[Any] = []
        ok_count = 0
        fail_count = 0

        for val in out[col]:
            if pd.isna(val) or str(val).strip() == "":
                decrypted_vals.append(pd.NA)
                continue
            try:
                plain = fernet.decrypt(str(val).strip().encode("utf-8")).decode("utf-8")
                decrypted_vals.append(plain)
                ok_count += 1
            except (InvalidToken, ValueError):
                decrypted_vals.append(val)
                fail_count += 1

        out[col] = decrypted_vals
        logs.append(
            f"Decrypted '{col}': {ok_count} succeeded, {fail_count} left untouched."
        )

    return out, logs


def profile_dataframe(
    df: pd.DataFrame,
    protected_columns: list[str] | None = None,
) -> dict[str, Any]:
    protected_set = {c.strip().lower() for c in (protected_columns or []) if c.strip()}
    missing_by_col = {
        col: int(
            df[col].isna().sum()
            + (
                df[col].astype(str).str.strip().str.lower().isin(NULL_TOKENS).sum()
                if df[col].dtype == object or str(df[col].dtype) == "string"
                else 0
            )
        )
        for col in df.columns
    }

    sample_df = df.head(5).copy()
    for col in sample_df.columns:
        if col.strip().lower() in protected_set:
            sample_df[col] = "<PROTECTED>"

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_by_col": missing_by_col,
        "sample_rows": sample_df.astype(str).to_dict(orient="records"),
    }


def _normalize_null_tokens(series: pd.Series) -> pd.Series:
    if series.dtype == object or str(series.dtype) == "string":
        mask = series.astype(str).str.strip().str.lower().isin(NULL_TOKENS)
        return series.mask(mask, pd.NA)
    return series


def _looks_like_numeric_with_units(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return False
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    cleaned = non_null.str.replace(r"[$€£¥₹,\s]", "", regex=True)
    cleaned = cleaned.str.replace(r"(min|mins|minutes|hrs|hours|kg|g|km|%)$", "", regex=True)
    numeric_matches = pd.to_numeric(cleaned, errors="coerce").notna().mean()
    return numeric_matches >= 0.75


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.replace(r"[$€£¥₹,\s]", "", regex=True)
    s = s.str.replace(r"(min|mins|minutes|hrs|hours|kg|g|km|%)$", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _looks_like_date_column(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    name_hint = bool(re.search(r"(date|time|timestamp|dt|created|updated|dob)", col_name, re.I))
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    sample = non_null.head(50)
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8 and not name_hint:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    ratio = parsed.notna().mean()
    return ratio >= 0.75 or (name_hint and ratio >= 0.4)


def generate_ai_cleaning_plan(profile: dict[str, Any], user_instruction: str = "") -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return (
            "GEMINI_API_KEY not set — using deterministic rule plan:\n"
            "1. Normalize column names to snake_case.\n"
            "2. Replace null/blank/placeholder tokens with NA and drop duplicate rows.\n"
            "3. Strip units/currency from numeric-like columns and cast to numeric.\n"
            "4. Lowercase & trim text variables.\n"
            "5. Parse date/time columns to ISO format and impute remaining missing values."
        )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are a senior data engineer. Given this dataset profile JSON, output a concise, "
            "actionable cleaning plan covering missing values, duplicates, numeric/text normalization, "
            "and date/time parsing. Also note any risks.\n"
            f"User instruction: {user_instruction or 'Standard full cleaning'}\n"
            f"Profile JSON:\n{json.dumps(profile, indent=2)}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text or "No plan generated."
    except Exception as exc:
        return f"AI plan fallback ({exc}): proceeding with standard deterministic cleaning."


def clean_dataset(
    df: pd.DataFrame,
    config: CleaningConfig,
) -> tuple[pd.DataFrame, list[str]]:
    logs: list[str] = []
    out = df.copy()

    protected_set = {
        c.strip().lower() for c in config.protected_columns if c.strip()
    } | {
        _to_snake_case(c) for c in config.protected_columns if c.strip()
    }

    # 1. Column names
    if config.standardize_columns:
        rename_map = {col: _to_snake_case(str(col)) for col in out.columns}
        out = out.rename(columns=rename_map)
        logs.append("Standardized column names to snake_case.")

    # 2. Normalize null/placeholder tokens (skip protected columns)
    for col in out.columns:
        if col in protected_set:
            continue
        out[col] = _normalize_null_tokens(out[col])

    # 3. Drop exact duplicates
    if config.drop_duplicates:
        before_rows = len(out)
        out = out.drop_duplicates().reset_index(drop=True)
        removed = before_rows - len(out)
        logs.append(f"Removed {removed} duplicate row(s).")

    # 4. Fix numbers, dates, and text variables (skip protected columns)
    explicit_date_cols = {_to_snake_case(c) for c in config.custom_date_columns if c.strip()}

    for col in out.columns:
        if col in protected_set:
            logs.append(f"Protected column '{col}' skipped during cleaning.")
            continue

        series = out[col]

        if config.parse_dates and (col in explicit_date_cols or _looks_like_date_column(col, series)):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            valid_count = int(parsed.notna().sum())
            if valid_count > 0:
                has_time = bool(
                    (parsed.dropna().dt.hour != 0).any()
                    or (parsed.dropna().dt.minute != 0).any()
                    or (parsed.dropna().dt.second != 0).any()
                )
                fmt = "%Y-%m-%d %H:%M:%S" if has_time else config.date_output_format
                out[col] = parsed.dt.strftime(fmt)
                out.loc[parsed.isna(), col] = pd.NA
                logs.append(f"Parsed date/time column '{col}' ({valid_count} valid values).")
                continue

        if config.clean_numbers and _looks_like_numeric_with_units(series):
            out[col] = _clean_numeric_series(series)
            logs.append(f"Normalized numeric column '{col}'.")
            continue

        if out[col].dtype == object or str(out[col].dtype) == "string":
            s = out[col].astype("string")
            if config.trim_whitespace:
                s = s.str.strip().str.replace(r"\s+", " ", regex=True)
            if config.lowercase_text:
                s = s.str.lower()
            out[col] = s
            logs.append(f"Normalized text column '{col}'.")

    # 5. Missing value handling (skip protected columns)
    cleanable_cols = [c for c in out.columns if c not in protected_set]

    if config.missing_numeric_strategy == "drop" or config.missing_text_strategy == "drop":
        before = len(out)
        subset_cols: list[str] = []
        if config.missing_numeric_strategy == "drop":
            subset_cols += [c for c in cleanable_cols if pd.api.types.is_numeric_dtype(out[c])]
        if config.missing_text_strategy == "drop":
            subset_cols += [c for c in cleanable_cols if not pd.api.types.is_numeric_dtype(out[c])]
        if subset_cols:
            out = out.dropna(subset=subset_cols).reset_index(drop=True)
            logs.append(f"Dropped {before - len(out)} row(s) due to missing values.")

    for col in cleanable_cols:
        missing_cnt = int(out[col].isna().sum())
        if missing_cnt == 0:
            continue

        if pd.api.types.is_numeric_dtype(out[col]):
            if config.missing_numeric_strategy == "median":
                val = out[col].median()
                out[col] = out[col].fillna(val)
                logs.append(f"Imputed {missing_cnt} missing value(s) in '{col}' with median ({val}).")
            elif config.missing_numeric_strategy == "mean":
                val = out[col].mean()
                out[col] = out[col].fillna(val)
                logs.append(f"Imputed {missing_cnt} missing value(s) in '{col}' with mean ({val:.2f}).")
            elif config.missing_numeric_strategy == "zero":
                out[col] = out[col].fillna(0)
                logs.append(f"Imputed {missing_cnt} missing value(s) in '{col}' with 0.")
        else:
            if config.missing_text_strategy == "mode":
                mode_vals = out[col].dropna().mode()
                if not mode_vals.empty:
                    val = mode_vals.iloc[0]
                    out[col] = out[col].fillna(val)
                    logs.append(f"Imputed {missing_cnt} missing value(s) in '{col}' with mode ('{val}').")
            elif config.missing_text_strategy == "unknown":
                fill_val = "unknown" if config.lowercase_text else "Unknown"
                out[col] = out[col].fillna(fill_val)
                logs.append(f"Imputed {missing_cnt} missing value(s) in '{col}' with '{fill_val}'.")

    return out, logs