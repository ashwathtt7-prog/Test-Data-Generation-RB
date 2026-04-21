"""Standardized metrics suite for evaluating synthetic data quality."""

import time
import tracemalloc
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sdmetrics.single_table import (
    KSComplement,
    TVComplement,
    ContingencySimilarity,
    CorrelationSimilarity,
    NewRowSynthesis,
)
from sdmetrics.reports.single_table import QualityReport
from config import EDGE_CASE_CONFIG


def compute_column_shapes(real: pd.DataFrame, synthetic: pd.DataFrame, metadata: dict) -> float:
    """Compute average KS/TV complement across all columns."""
    scores = []
    for col in real.columns:
        if col not in synthetic.columns:
            continue
        try:
            if real[col].dtype in ["float64", "int64", "float32", "int32"]:
                score = KSComplement.compute(
                    real_data=real[[col]],
                    synthetic_data=synthetic[[col]],
                    metadata={"columns": {col: {"sdtype": "numerical"}}}
                )
            else:
                score = TVComplement.compute(
                    real_data=real[[col]],
                    synthetic_data=synthetic[[col]],
                    metadata={"columns": {col: {"sdtype": "categorical"}}}
                )
            if not np.isnan(score):
                scores.append(score)
        except Exception:
            continue
    return np.mean(scores) if scores else 0.0


def compute_correlation_similarity(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    """Compute correlation matrix similarity between real and synthetic."""
    # Select only numeric columns
    num_cols = real.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c in synthetic.columns]

    if len(num_cols) < 2:
        return 1.0  # trivially similar

    real_corr = real[num_cols].corr().values
    synth_corr = synthetic[num_cols].corr().values

    # Replace NaN with 0
    real_corr = np.nan_to_num(real_corr)
    synth_corr = np.nan_to_num(synth_corr)

    # Use upper triangle only
    mask = np.triu_indices_from(real_corr, k=1)
    if len(mask[0]) == 0:
        return 1.0

    real_upper = real_corr[mask]
    synth_upper = synth_corr[mask]

    # 1 - MAE (so higher is better)
    mae = np.mean(np.abs(real_upper - synth_upper))
    return max(0.0, 1.0 - mae)


def compute_edge_case_preservation(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict:
    """Measure how well edge cases from real data are preserved in synthetic."""
    tail_pct = EDGE_CASE_CONFIG["numeric_tail_percentile"]
    rare_thresh = EDGE_CASE_CONFIG["categorical_rarity_threshold"]

    results = {
        "numeric_tail_recall": [],
        "rare_category_recall": [],
        "null_pattern_similarity": [],
    }

    for col in real.columns:
        if col not in synthetic.columns:
            continue

        # Numeric tail preservation
        if real[col].dtype in ["float64", "int64", "float32", "int32"]:
            real_vals = real[col].dropna()
            synth_vals = synthetic[col].dropna()
            if len(real_vals) == 0 or len(synth_vals) == 0:
                continue

            low_thresh = real_vals.quantile(tail_pct)
            high_thresh = real_vals.quantile(1 - tail_pct)

            # Check if synthetic data reaches into the tails
            real_low_frac = (real_vals <= low_thresh).mean()
            synth_low_frac = (synth_vals <= low_thresh).mean() if len(synth_vals) > 0 else 0

            real_high_frac = (real_vals >= high_thresh).mean()
            synth_high_frac = (synth_vals >= high_thresh).mean() if len(synth_vals) > 0 else 0

            # Recall: how much of the tail density is captured
            if real_low_frac > 0:
                low_recall = min(synth_low_frac / real_low_frac, 1.0)
            else:
                low_recall = 1.0
            if real_high_frac > 0:
                high_recall = min(synth_high_frac / real_high_frac, 1.0)
            else:
                high_recall = 1.0

            results["numeric_tail_recall"].append((low_recall + high_recall) / 2)

        # Categorical rare value preservation
        elif real[col].dtype == "object" or str(real[col].dtype) == "category":
            real_counts = real[col].value_counts(normalize=True)
            rare_cats = real_counts[real_counts < rare_thresh].index.tolist()

            if len(rare_cats) > 0:
                synth_cats = set(synthetic[col].dropna().unique())
                preserved = sum(1 for c in rare_cats if c in synth_cats)
                results["rare_category_recall"].append(preserved / len(rare_cats))

        # Null pattern similarity
        if EDGE_CASE_CONFIG["null_columns"]:
            real_null_rate = real[col].isna().mean()
            synth_null_rate = synthetic[col].isna().mean()
            similarity = 1.0 - abs(real_null_rate - synth_null_rate)
            results["null_pattern_similarity"].append(similarity)

    return {
        "numeric_tail_recall": np.mean(results["numeric_tail_recall"]) if results["numeric_tail_recall"] else None,
        "rare_category_recall": np.mean(results["rare_category_recall"]) if results["rare_category_recall"] else None,
        "null_pattern_similarity": np.mean(results["null_pattern_similarity"]) if results["null_pattern_similarity"] else None,
    }


def compute_privacy_score(real: pd.DataFrame, synthetic: pd.DataFrame, sample_size: int = 1000) -> float:
    """Compute privacy score using nearest-neighbor distance ratio.

    Higher = better privacy (synthetic rows are farther from real rows).
    """
    # Only use numeric columns
    num_cols = real.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c in synthetic.columns]

    if len(num_cols) < 1:
        return None

    real_num = real[num_cols].fillna(0).values
    synth_num = synthetic[num_cols].fillna(0).values

    # Subsample for performance
    if len(real_num) > sample_size:
        idx = np.random.choice(len(real_num), sample_size, replace=False)
        real_num = real_num[idx]
    if len(synth_num) > sample_size:
        idx = np.random.choice(len(synth_num), sample_size, replace=False)
        synth_num = synth_num[idx]

    # Normalize
    col_std = real_num.std(axis=0)
    col_std[col_std == 0] = 1.0
    real_num = real_num / col_std
    synth_num = synth_num / col_std

    # Find nearest neighbor distance from synthetic to real
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
    nn.fit(real_num)
    distances, _ = nn.kneighbors(synth_num)
    avg_nn_dist = distances.mean()

    # Find nearest neighbor distance within real (baseline)
    if len(real_num) > 1:
        nn_real = NearestNeighbors(n_neighbors=2, algorithm="auto")
        nn_real.fit(real_num)
        real_distances, _ = nn_real.kneighbors(real_num)
        real_nn_dist = real_distances[:, 1].mean()  # second nearest (first is self)
    else:
        real_nn_dist = 1.0

    # Ratio: >1 means synthetic is farther from real than real-to-real
    if real_nn_dist > 0:
        privacy_ratio = avg_nn_dist / real_nn_dist
    else:
        privacy_ratio = float("inf")

    # Normalize to 0-1 score (cap ratio at 2.0 for scoring)
    privacy_score = min(privacy_ratio / 2.0, 1.0)
    return privacy_score


def compute_relational_integrity(
    real_tables: dict[str, pd.DataFrame],
    synthetic_tables: dict[str, pd.DataFrame],
    relationships: list[dict],
) -> dict:
    """Check FK validity and cardinality preservation in multi-table output."""
    results = {
        "fk_validity_rate": [],
        "orphan_row_count": 0,
        "cardinality_mae": [],
    }

    for rel in relationships:
        parent = rel["parent"]
        child = rel["child"]
        pk = rel["parent_key"]
        fk = rel["child_key"]

        if parent not in synthetic_tables or child not in synthetic_tables:
            continue

        synth_parent = synthetic_tables[parent]
        synth_child = synthetic_tables[child]
        real_parent = real_tables.get(parent)
        real_child = real_tables.get(child)

        # FK validity: all child FK values must exist in parent PK
        parent_keys = set(synth_parent[pk].dropna().unique())
        child_fks = synth_child[fk].dropna()
        valid = child_fks.isin(parent_keys).sum()
        total = len(child_fks)
        if total > 0:
            results["fk_validity_rate"].append(valid / total)
            results["orphan_row_count"] += (total - valid)
        else:
            results["fk_validity_rate"].append(1.0)

        # Cardinality preservation: compare child-per-parent distribution
        if real_parent is not None and real_child is not None:
            real_card = real_child.groupby(fk).size()
            synth_card = synth_child.groupby(fk).size()

            real_mean = real_card.mean()
            synth_mean = synth_card.mean() if len(synth_card) > 0 else 0

            if real_mean > 0:
                card_error = abs(real_mean - synth_mean) / real_mean
                results["cardinality_mae"].append(max(0, 1 - card_error))

    return {
        "fk_validity_rate": np.mean(results["fk_validity_rate"]) if results["fk_validity_rate"] else None,
        "orphan_row_count": results["orphan_row_count"],
        "cardinality_similarity": np.mean(results["cardinality_mae"]) if results["cardinality_mae"] else None,
    }


class BenchmarkTimer:
    """Context manager to track training time, generation time, and memory."""

    def __init__(self):
        self.train_time = 0
        self.gen_time = 0
        self.peak_memory_mb = 0
        self._phase = None
        self._start = None

    def start_training(self):
        tracemalloc.start()
        self._phase = "train"
        self._start = time.time()

    def end_training(self):
        self.train_time = time.time() - self._start
        _, peak = tracemalloc.get_traced_memory()
        self.peak_memory_mb = max(self.peak_memory_mb, peak / (1024 * 1024))

    def start_generation(self):
        self._phase = "gen"
        self._start = time.time()

    def end_generation(self):
        self.gen_time = time.time() - self._start
        _, peak = tracemalloc.get_traced_memory()
        self.peak_memory_mb = max(self.peak_memory_mb, peak / (1024 * 1024))
        tracemalloc.stop()

    def get_metrics(self) -> dict:
        return {
            "train_time_sec": round(self.train_time, 2),
            "gen_time_sec": round(self.gen_time, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }
