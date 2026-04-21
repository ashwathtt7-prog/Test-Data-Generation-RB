"""Configuration for the synthetic data benchmark harness."""

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TELECOM_DB_PATH = os.path.join(os.path.dirname(PROJECT_ROOT), "datasets", "telecom_source.db")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Methods to benchmark
CPU_METHODS = [
    "gaussian_copula",
    "ctgan",
    "tvae",
    "bayesian_network",
]

# Tables to benchmark for single-table experiments (representative mix)
# - 1 reference table, 2 entity tables, 2 event tables
SINGLE_TABLE_TARGETS = [
    "SVC_PLAN_REF",    # reference / lookup (20 rows)
    "CUST_MSTR",       # entity / master (5000 rows)
    "SUBSCR_ACCT",     # entity / master (8000 rows)
    "PYMT",            # event / transactional (12000 rows)
    "CDR_REC",         # event / transactional (30000 rows)
]

# Multi-table subtree for relational benchmark
# Customer -> Billing Account -> Invoice -> Invoice Line Item
MULTI_TABLE_SUBTREE = {
    "root": "CUST_MSTR",
    "tables": ["CUST_MSTR", "BLNG_ACCT", "INVC", "INVC_LN_ITEM"],
    "relationships": [
        {"parent": "CUST_MSTR", "child": "BLNG_ACCT", "parent_key": "CUST_ID", "child_key": "CUST_ID"},
        {"parent": "BLNG_ACCT", "child": "INVC", "parent_key": "BLNG_ACCT_ID", "child_key": "BLNG_ACCT_ID"},
        {"parent": "INVC", "child": "INVC_LN_ITEM", "parent_key": "INVC_ID", "child_key": "INVC_ID"},
    ]
}

# Number of synthetic rows to generate (as fraction of original)
SAMPLE_FRACTION = 1.0  # generate same number of rows as original

# Edge case detection config
EDGE_CASE_CONFIG = {
    "numeric_tail_percentile": 0.05,  # bottom/top 5% are edge cases
    "categorical_rarity_threshold": 0.01,  # categories with <1% frequency
    "null_columns": True,  # track null pattern preservation
}
