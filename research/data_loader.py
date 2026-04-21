"""Load data from telecom SQLite DB and public benchmark datasets."""

import sqlite3
import pandas as pd
import numpy as np
from config import TELECOM_DB_PATH, MULTI_TABLE_SUBTREE


def get_telecom_connection():
    """Get a read-only connection to the telecom DB."""
    conn = sqlite3.connect(f"file:{TELECOM_DB_PATH}?mode=ro", uri=True)
    return conn


def load_single_table(table_name: str) -> pd.DataFrame:
    """Load a single table from the telecom DB."""
    conn = get_telecom_connection()
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df


def load_multi_table() -> dict[str, pd.DataFrame]:
    """Load the multi-table subtree for relational benchmarks."""
    conn = get_telecom_connection()
    tables = {}
    for table_name in MULTI_TABLE_SUBTREE["tables"]:
        tables[table_name] = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return tables


def get_table_metadata(table_name: str) -> dict:
    """Get column types and constraints for a table."""
    conn = get_telecom_connection()
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = cursor.fetchall()
    cursor.execute(f"PRAGMA foreign_key_list({table_name})")
    fks = cursor.fetchall()
    conn.close()

    col_info = {}
    pk_cols = []
    for col in columns:
        cid, name, dtype, notnull, default, is_pk = col
        col_info[name] = {
            "type": dtype,
            "notnull": bool(notnull),
            "default": default,
            "is_pk": bool(is_pk),
        }
        if is_pk:
            pk_cols.append(name)

    fk_info = []
    for fk in fks:
        fk_info.append({
            "parent_table": fk[2],
            "from_col": fk[3],
            "to_col": fk[4],
        })

    return {"columns": col_info, "primary_keys": pk_cols, "foreign_keys": fk_info}


def generate_public_benchmark_dataset() -> pd.DataFrame:
    """Generate a synthetic 'Adult-like' benchmark dataset for testing.

    Uses a locally generated dataset that mimics the Adult/Census structure
    so we don't need network access.
    """
    np.random.seed(42)
    n = 5000

    age = np.random.normal(38, 13, n).clip(17, 90).astype(int)

    workclass_opts = ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
                      "Local-gov", "State-gov", "Without-pay", "Never-worked"]
    workclass_probs = [0.694, 0.08, 0.04, 0.04, 0.06, 0.04, 0.006, 0.04]
    workclass = np.random.choice(workclass_opts, n, p=workclass_probs)

    education_opts = ["Bachelors", "Some-college", "11th", "HS-grad", "Prof-school",
                      "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th",
                      "Masters", "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"]
    education_probs = [0.16, 0.22, 0.04, 0.32, 0.02, 0.03, 0.04, 0.02,
                       0.02, 0.01, 0.05, 0.005, 0.03, 0.01, 0.005, 0.02]
    education = np.random.choice(education_opts, n, p=education_probs)

    education_num = np.random.randint(1, 17, n)

    marital_opts = ["Married-civ-spouse", "Divorced", "Never-married",
                    "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"]
    marital_probs = [0.46, 0.14, 0.33, 0.03, 0.03, 0.005, 0.005]
    marital_status = np.random.choice(marital_opts, n, p=marital_probs)

    occupation_opts = ["Tech-support", "Craft-repair", "Other-service", "Sales",
                       "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
                       "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                       "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces"]
    occupation = np.random.choice(occupation_opts, n)

    hours_per_week = np.random.normal(40, 12, n).clip(1, 99).astype(int)
    capital_gain = np.zeros(n)
    gain_mask = np.random.random(n) < 0.08
    capital_gain[gain_mask] = np.random.exponential(10000, gain_mask.sum())
    capital_loss = np.zeros(n)
    loss_mask = np.random.random(n) < 0.05
    capital_loss[loss_mask] = np.random.exponential(1000, loss_mask.sum())

    income = np.where(
        (age > 30) & (hours_per_week > 40) & (np.isin(education, ["Bachelors", "Masters", "Doctorate", "Prof-school"])),
        np.random.choice([">50K", "<=50K"], n, p=[0.6, 0.4]),
        np.random.choice([">50K", "<=50K"], n, p=[0.15, 0.85])
    )

    # Inject edge cases
    # Age outliers
    age[0:5] = [95, 92, 17, 99, 88]
    # Rare workclass
    workclass[0:3] = ["Never-worked", "Without-pay", "Without-pay"]
    # Zero hours
    hours_per_week[10:13] = [1, 2, 1]
    # Extreme capital gain
    capital_gain[20:23] = [99999, 85000, 75000]

    df = pd.DataFrame({
        "age": age,
        "workclass": workclass,
        "education": education,
        "education_num": education_num,
        "marital_status": marital_status,
        "occupation": occupation,
        "hours_per_week": hours_per_week,
        "capital_gain": capital_gain.astype(int),
        "capital_loss": capital_loss.astype(int),
        "income": income,
    })

    return df
