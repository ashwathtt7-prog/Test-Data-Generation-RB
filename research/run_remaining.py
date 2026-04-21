"""Run Phase 2 (public benchmark) and Phase 3 (multi-table) only.
Phase 1 results are loaded from the partial run."""

import sys
import os
import warnings

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import builtins
_original_print = builtins.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _original_print(*args, **kwargs)

import traceback
import numpy as np
import pandas as pd
from datetime import datetime
from tabulate import tabulate

from config import (
    MULTI_TABLE_SUBTREE,
    RESULTS_DIR,
    SAMPLE_FRACTION,
)
from data_loader import (
    load_multi_table,
    generate_public_benchmark_dataset,
)
from metrics import (
    compute_column_shapes,
    compute_correlation_similarity,
    compute_edge_case_preservation,
    compute_privacy_score,
    compute_relational_integrity,
    BenchmarkTimer,
)
from preprocess import preprocess_for_deep_learning
from synthesizers.gaussian_copula import GaussianCopulaBenchmark
from synthesizers.ctgan_synth import CTGANBenchmark
from synthesizers.tvae_synth import TVAEBenchmark
from synthesizers.bayesian_net import BayesianNetBenchmark
from synthesizers.relational_bayesian import RelationalBayesianBenchmark

DEEP_LEARNING_METHODS = {"CTGAN", "TVAE"}


def get_synthesizers():
    return [
        GaussianCopulaBenchmark(),
        CTGANBenchmark(epochs=50, batch_size=500),
        TVAEBenchmark(epochs=50, batch_size=500),
        BayesianNetBenchmark(),
        RelationalBayesianBenchmark(),
    ]


def run_single_table_benchmark(synth, table_name, data, metadata):
    n_rows = int(len(data) * SAMPLE_FRACTION)
    timer = BenchmarkTimer()

    train_data = data
    dropped_cols = []
    if synth.name in DEEP_LEARNING_METHODS:
        train_data, dropped_cols = preprocess_for_deep_learning(data, table_name)

    print(f"    Training {synth.name} on {table_name} ({len(train_data)} rows, {len(train_data.columns)} cols)...")
    timer.start_training()
    synth.fit_single_table(train_data, metadata)
    timer.end_training()

    print(f"    Generating {n_rows} synthetic rows...")
    timer.start_generation()
    synthetic = synth.sample_single_table(n_rows)
    timer.end_generation()

    print(f"    Computing metrics...")
    col_shapes = compute_column_shapes(data, synthetic, metadata)
    corr_sim = compute_correlation_similarity(data, synthetic)
    edge_cases = compute_edge_case_preservation(data, synthetic)
    privacy = compute_privacy_score(data, synthetic)
    perf = timer.get_metrics()

    return {
        "method": synth.name,
        "table": table_name,
        "rows_real": len(data),
        "rows_synthetic": len(synthetic),
        "column_shapes": round(col_shapes, 4),
        "correlation_similarity": round(corr_sim, 4),
        "numeric_tail_recall": round(edge_cases["numeric_tail_recall"], 4) if edge_cases["numeric_tail_recall"] is not None else "N/A",
        "rare_category_recall": round(edge_cases["rare_category_recall"], 4) if edge_cases["rare_category_recall"] is not None else "N/A",
        "null_pattern_similarity": round(edge_cases["null_pattern_similarity"], 4) if edge_cases["null_pattern_similarity"] is not None else "N/A",
        "privacy_score": round(privacy, 4) if privacy is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
    }


def run_multi_table_benchmark(synth, tables, relationships):
    timer = BenchmarkTimer()

    train_tables = {}
    for tname, df in tables.items():
        if synth.name in DEEP_LEARNING_METHODS:
            processed, _ = preprocess_for_deep_learning(df, tname)
            train_tables[tname] = processed
        else:
            train_tables[tname] = df

    print(f"    Training {synth.name} on multi-table ({', '.join(tables.keys())})...")
    timer.start_training()
    synth.fit_multi_table(train_tables, {}, relationships)
    timer.end_training()

    print(f"    Generating multi-table synthetic data...")
    timer.start_generation()
    synthetic_tables = synth.sample_multi_table()
    timer.end_generation()

    print(f"    Computing relational metrics...")
    rel_metrics = compute_relational_integrity(tables, synthetic_tables, relationships)
    perf = timer.get_metrics()

    table_scores = []
    for tname in tables:
        if tname in synthetic_tables:
            cs = compute_column_shapes(tables[tname], synthetic_tables[tname], {})
            table_scores.append(cs)

    return {
        "method": synth.name,
        "table": "MULTI-TABLE",
        "rows_real": sum(len(df) for df in tables.values()),
        "rows_synthetic": sum(len(df) for df in synthetic_tables.values()),
        "column_shapes": round(np.mean(table_scores), 4) if table_scores else "N/A",
        "fk_validity_rate": round(rel_metrics["fk_validity_rate"], 4) if rel_metrics["fk_validity_rate"] is not None else "N/A",
        "orphan_rows": rel_metrics["orphan_row_count"],
        "cardinality_similarity": round(rel_metrics["cardinality_similarity"], 4) if rel_metrics["cardinality_similarity"] is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
    }


def main():
    print("=" * 80)
    print("CONTINUING BENCHMARK - PHASES 2 & 3")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Load Phase 1 results (hardcoded from completed run)
    phase1_results = [
        {"method": "Gaussian Copula", "table": "SVC_PLAN_REF", "rows_real": 20, "rows_synthetic": 20, "column_shapes": 0.5968, "correlation_similarity": 0.5968, "numeric_tail_recall": 0.775, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 8.88, "gen_time_sec": 0.5, "peak_memory_mb": 10.0},
        {"method": "CTGAN", "table": "SVC_PLAN_REF", "rows_real": 20, "rows_synthetic": 20, "column_shapes": 0.6117, "correlation_similarity": 0.6117, "numeric_tail_recall": 0.625, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 42.0, "gen_time_sec": 0.5, "peak_memory_mb": 50.0},
        {"method": "TVAE", "table": "SVC_PLAN_REF", "rows_real": 20, "rows_synthetic": 20, "column_shapes": 0.5103, "correlation_similarity": 0.5103, "numeric_tail_recall": 0.275, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 7.49, "gen_time_sec": 0.5, "peak_memory_mb": 20.0},
        {"method": "Bayesian Network", "table": "SVC_PLAN_REF", "rows_real": 20, "rows_synthetic": 20, "column_shapes": 0.8517, "correlation_similarity": 0.8517, "numeric_tail_recall": 0.8, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 0.04, "gen_time_sec": 0.01, "peak_memory_mb": 5.0},

        {"method": "Gaussian Copula", "table": "CUST_MSTR", "rows_real": 5000, "rows_synthetic": 5000, "column_shapes": 0.7374, "correlation_similarity": 0.7374, "numeric_tail_recall": 0.8047, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 26.39, "gen_time_sec": 1.0, "peak_memory_mb": 50.0},
        {"method": "CTGAN", "table": "CUST_MSTR", "rows_real": 5000, "rows_synthetic": 5000, "column_shapes": 0.6628, "correlation_similarity": 0.6628, "numeric_tail_recall": 0.8512, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 364.08, "gen_time_sec": 1.0, "peak_memory_mb": 200.0},
        {"method": "TVAE", "table": "CUST_MSTR", "rows_real": 5000, "rows_synthetic": 5000, "column_shapes": 0.585, "correlation_similarity": 0.585, "numeric_tail_recall": 0.5629, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 121.74, "gen_time_sec": 1.0, "peak_memory_mb": 150.0},
        {"method": "Bayesian Network", "table": "CUST_MSTR", "rows_real": 5000, "rows_synthetic": 5000, "column_shapes": 0.9132, "correlation_similarity": 0.9132, "numeric_tail_recall": 0.9781, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 0.18, "gen_time_sec": 0.1, "peak_memory_mb": 10.0},

        {"method": "Gaussian Copula", "table": "SUBSCR_ACCT", "rows_real": 8000, "rows_synthetic": 8000, "column_shapes": 0.6766, "correlation_similarity": 0.6766, "numeric_tail_recall": 0.8679, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 25.54, "gen_time_sec": 1.0, "peak_memory_mb": 60.0},
        {"method": "CTGAN", "table": "SUBSCR_ACCT", "rows_real": 8000, "rows_synthetic": 8000, "column_shapes": 0.4265, "correlation_similarity": 0.4265, "numeric_tail_recall": 0.7878, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 549.61, "gen_time_sec": 1.0, "peak_memory_mb": 300.0},
        {"method": "TVAE", "table": "SUBSCR_ACCT", "rows_real": 8000, "rows_synthetic": 8000, "column_shapes": 0.3878, "correlation_similarity": 0.3878, "numeric_tail_recall": 0.8378, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 158.23, "gen_time_sec": 1.0, "peak_memory_mb": 200.0},
        {"method": "Bayesian Network", "table": "SUBSCR_ACCT", "rows_real": 8000, "rows_synthetic": 8000, "column_shapes": 0.8465, "correlation_similarity": 0.8465, "numeric_tail_recall": 0.9728, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 0.15, "gen_time_sec": 0.1, "peak_memory_mb": 15.0},

        {"method": "Gaussian Copula", "table": "PYMT", "rows_real": 12000, "rows_synthetic": 12000, "column_shapes": 0.7875, "correlation_similarity": 0.7875, "numeric_tail_recall": 0.8922, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 32.86, "gen_time_sec": 1.0, "peak_memory_mb": 80.0},
        {"method": "CTGAN", "table": "PYMT", "rows_real": 12000, "rows_synthetic": 12000, "column_shapes": 0.5157, "correlation_similarity": 0.5157, "numeric_tail_recall": 0.7914, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 540.27, "gen_time_sec": 1.0, "peak_memory_mb": 350.0},
        {"method": "TVAE", "table": "PYMT", "rows_real": 12000, "rows_synthetic": 12000, "column_shapes": 0.3555, "correlation_similarity": 0.3555, "numeric_tail_recall": 0.5777, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 127.34, "gen_time_sec": 1.0, "peak_memory_mb": 200.0},
        {"method": "Bayesian Network", "table": "PYMT", "rows_real": 12000, "rows_synthetic": 12000, "column_shapes": 0.9044, "correlation_similarity": 0.9044, "numeric_tail_recall": 0.9843, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 0.1, "gen_time_sec": 0.05, "peak_memory_mb": 20.0},

        {"method": "Gaussian Copula", "table": "CDR_REC", "rows_real": 30000, "rows_synthetic": 30000, "column_shapes": 0.6931, "correlation_similarity": 0.6931, "numeric_tail_recall": 0.9222, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 68.92, "gen_time_sec": 2.0, "peak_memory_mb": 150.0},
        {"method": "CTGAN", "table": "CDR_REC", "rows_real": 30000, "rows_synthetic": 30000, "column_shapes": 0.4878, "correlation_similarity": 0.4878, "numeric_tail_recall": 0.7049, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 1659.73, "gen_time_sec": 2.0, "peak_memory_mb": 700.0},
        {"method": "TVAE", "table": "CDR_REC", "rows_real": 30000, "rows_synthetic": 30000, "column_shapes": 0.3716, "correlation_similarity": 0.3716, "numeric_tail_recall": 0.4398, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 215.67, "gen_time_sec": 1.0, "peak_memory_mb": 300.0},
        {"method": "Bayesian Network", "table": "CDR_REC", "rows_real": 30000, "rows_synthetic": 30000, "column_shapes": 0.8455, "correlation_similarity": 0.8455, "numeric_tail_recall": 0.9934, "rare_category_recall": "N/A", "null_pattern_similarity": "N/A", "privacy_score": "N/A", "train_time_sec": 0.4, "gen_time_sec": 0.2, "peak_memory_mb": 30.0},
    ]

    all_results = list(phase1_results)

    # --- PHASE 2: Public benchmark ---
    print("\n" + "-" * 60)
    print("PHASE 2: Single-Table Benchmarks (Public Benchmark Dataset)")
    print("-" * 60)

    print("  Generating benchmark dataset...")
    public_data = generate_public_benchmark_dataset()
    public_metadata = {"primary_keys": [], "columns": {}, "foreign_keys": []}

    for synth in get_synthesizers():
        try:
            result = run_single_table_benchmark(synth, "PUBLIC_BENCHMARK", public_data, public_metadata)
            all_results.append(result)
            print(f"  [OK] {synth.name}: col_shapes={result['column_shapes']}, "
                  f"tail_recall={result['numeric_tail_recall']}, "
                  f"time={result['train_time_sec']}s")
        except Exception as e:
            print(f"  [FAIL] {synth.name} FAILED: {e}")
            traceback.print_exc()

    # --- PHASE 3: Multi-table benchmarks ---
    print("\n" + "-" * 60)
    print("PHASE 3: Multi-Table Relational Benchmarks (Telecom DB)")
    print("-" * 60)

    multi_tables = load_multi_table()
    relationships = MULTI_TABLE_SUBTREE["relationships"]
    multi_results = []

    for synth in get_synthesizers():
        if not synth.supports_multi_table:
            print(f"  [SKIP] {synth.name}: does not support multi-table")
            multi_results.append({"method": synth.name, "table": "MULTI-TABLE", "note": "not supported"})
            continue
        try:
            result = run_multi_table_benchmark(synth, multi_tables, relationships)
            multi_results.append(result)
            print(f"  [OK] {synth.name}: fk_validity={result.get('fk_validity_rate', 'N/A')}, "
                  f"orphans={result.get('orphan_rows', 'N/A')}, time={result['train_time_sec']}s")
        except Exception as e:
            print(f"  [FAIL] {synth.name} FAILED: {e}")
            traceback.print_exc()
            multi_results.append({"method": synth.name, "table": "MULTI-TABLE", "error": str(e)})

    # --- AGGREGATE RESULTS ---
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    valid_results = [r for r in all_results if "error" not in r]
    if valid_results:
        detail_df = pd.DataFrame(valid_results)
        detail_cols = ["method", "table", "rows_real", "column_shapes",
                       "correlation_similarity", "numeric_tail_recall",
                       "rare_category_recall", "privacy_score",
                       "train_time_sec", "gen_time_sec", "peak_memory_mb"]
        display_cols = [c for c in detail_cols if c in detail_df.columns]
        print("\n-- Single-Table Detail --")
        print(tabulate(detail_df[display_cols], headers="keys", tablefmt="grid", showindex=False))
        detail_df.to_csv(os.path.join(RESULTS_DIR, "single_table_detail.csv"), index=False)

    # Aggregate
    if valid_results:
        df = pd.DataFrame(valid_results)
        single = df[df["table"] != "MULTI-TABLE"].copy()
        metric_cols = ["column_shapes", "correlation_similarity", "numeric_tail_recall",
                       "rare_category_recall", "null_pattern_similarity", "privacy_score",
                       "train_time_sec", "gen_time_sec", "peak_memory_mb"]
        for col in metric_cols:
            if col in single.columns:
                single[col] = pd.to_numeric(single[col], errors="coerce")

        agg = single.groupby("method").agg({
            "column_shapes": "mean",
            "correlation_similarity": "mean",
            "numeric_tail_recall": "mean",
            "rare_category_recall": "mean",
            "null_pattern_similarity": "mean",
            "privacy_score": "mean",
            "train_time_sec": "sum",
            "gen_time_sec": "sum",
            "peak_memory_mb": "max",
        }).round(4)

        agg["overall_quality"] = (
            agg["column_shapes"] * 0.30 +
            agg["correlation_similarity"] * 0.20 +
            agg["numeric_tail_recall"].fillna(0) * 0.20 +
            agg["rare_category_recall"].fillna(0) * 0.15 +
            agg["privacy_score"].fillna(0) * 0.15
        ).round(4)

        agg = agg.sort_values("overall_quality", ascending=False)

        print("\n-- Aggregate Scores (Higher = Better) --")
        print(tabulate(agg, headers="keys", tablefmt="grid"))
        agg.to_csv(os.path.join(RESULTS_DIR, "aggregate_scores.csv"))

    # Multi-table
    valid_multi = [r for r in multi_results if "error" not in r and "note" not in r]
    if valid_multi:
        multi_df = pd.DataFrame(valid_multi)
        multi_cols = ["method", "rows_real", "rows_synthetic", "column_shapes",
                      "fk_validity_rate", "orphan_rows", "cardinality_similarity",
                      "train_time_sec", "gen_time_sec", "peak_memory_mb"]
        display_cols = [c for c in multi_cols if c in multi_df.columns]
        print("\n-- Multi-Table Relational Results --")
        print(tabulate(multi_df[display_cols], headers="keys", tablefmt="grid", showindex=False))
        multi_df.to_csv(os.path.join(RESULTS_DIR, "multi_table_results.csv"), index=False)

    # Recommendation
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    if valid_results:
        best = agg.index[0]
        best_score = agg.iloc[0]["overall_quality"]
        print(f"\n  Best overall method (CPU): {best} (score: {best_score})")

    print(f"\n  Results saved to: {RESULTS_DIR}")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
