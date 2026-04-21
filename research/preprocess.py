"""Preprocessing utilities to make data CPU-friendly for deep learning synthesizers."""

import pandas as pd
import numpy as np


# Columns to exclude from CTGAN/TVAE training (high-cardinality free text, names, etc.)
# These columns cause one-hot explosion and are better handled by rule-based methods
HIGH_CARDINALITY_EXCLUSIONS = {
    "CUST_MSTR": ["CUST_FRST_NM", "CUST_LST_NM", "CUST_MID_NM"],
    "SUBSCR_ACCT": ["IMSI_NUM", "MSISDN_NUM", "ICCID_NUM"],
    "CDR_REC": ["ORIG_MSISDN", "DEST_MSISDN"],
    "PYMT": ["PYMT_CONF_NUM"],
}

# Max unique values for categorical columns before they get hashed/bucketed
MAX_CATEGORICAL_CARDINALITY = 50


def preprocess_for_deep_learning(data: pd.DataFrame, table_name: str) -> tuple[pd.DataFrame, list[str]]:
    """Preprocess a table for CTGAN/TVAE by handling high-cardinality columns.

    Returns (processed_df, dropped_columns).
    """
    df = data.copy()
    dropped = []

    # Drop known high-cardinality columns
    if table_name in HIGH_CARDINALITY_EXCLUSIONS:
        for col in HIGH_CARDINALITY_EXCLUSIONS[table_name]:
            if col in df.columns:
                df = df.drop(columns=[col])
                dropped.append(col)

    # For remaining object columns, cap cardinality
    for col in df.select_dtypes(include=["object"]).columns:
        n_unique = df[col].nunique()
        if n_unique > MAX_CATEGORICAL_CARDINALITY:
            # Keep top categories, bucket rest as "OTHER"
            top_cats = df[col].value_counts().head(MAX_CATEGORICAL_CARDINALITY - 1).index
            df[col] = df[col].where(df[col].isin(top_cats), "OTHER")

    return df, dropped


def restore_dropped_columns(synthetic: pd.DataFrame, real: pd.DataFrame,
                           dropped_cols: list[str]) -> pd.DataFrame:
    """Restore dropped columns using sampling from real data distributions."""
    df = synthetic.copy()
    for col in dropped_cols:
        if col in real.columns:
            # Sample from real values to preserve distribution
            real_vals = real[col].dropna().values
            if len(real_vals) > 0:
                df[col] = np.random.choice(real_vals, size=len(df), replace=True)
            else:
                df[col] = None
    return df
