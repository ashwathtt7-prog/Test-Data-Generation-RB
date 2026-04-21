"""Main benchmark runner - executes all CPU methods and produces metrics table."""

import sys
import os
import json
import warnings

# Fix Windows console encoding and buffering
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
    SINGLE_TABLE_TARGETS,
    MULTI_TABLE_SUBTREE,
    RESULTS_DIR,
    SAMPLE_FRACTION,
)
from data_loader import (
    load_single_table,
    load_multi_table,
    get_table_metadata,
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
from preprocess import preprocess_for_deep_learning, restore_dropped_columns
from synthesizers.gaussian_copula import GaussianCopulaBenchmark
from synthesizers.ctgan_synth import CTGANBenchmark
from synthesizers.tvae_synth import TVAEBenchmark
from synthesizers.bayesian_net import BayesianNetBenchmark


# Methods that need preprocessing for high-cardinality columns
DEEP_LEARNING_METHODS = {"CTGAN", "TVAE"}


def get_synthesizers():
    return [
        GaussianCopulaBenchmark(),
        CTGANBenchmark(epochs=50, batch_size=500),
        TVAEBenchmark(epochs=50, batch_size=500),
        BayesianNetBenchmark(),
    ]


def run_single_table_benchmark(synth, table_name: str, data: pd.DataFrame, metadata: dict) -> dict:
    """Run a single-table benchmark for one method on one table."""
    n_rows = int(len(data) * SAMPLE_FRACTION)
    timer = BenchmarkTimer()

    # Preprocess for deep learning methods
    train_data = data
    dropped_cols = []
    if synth.name in DEEP_LEARNING_METHODS:
        train_data, dropped_cols = preprocess_for_deep_learning(data, table_name)
        if dropped_cols:
            print(f"      (dropped high-cardinality cols: {dropped_cols})")

    print(f"    Training {synth.name} on {table_name} ({len(train_data)} rows, {len(train_data.columns)} cols)...")
    timer.start_training()
    synth.fit_single_table(train_data, metadata)
    timer.end_training()

    print(f"    Generating {n_rows} synthetic rows...")
    timer.start_generation()
    synthetic = synth.sample_single_table(n_rows)
    timer.end_generation()

    # Restore dropped columns for fair comparison
    if dropped_cols:
        synthetic = restore_dropped_columns(synthetic, data, dropped_cols)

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


def run_multi_table_benchmark(synth, tables: dict, relationships: list) -> dict:
    """Run multi-table benchmark for one method."""
    timer = BenchmarkTimer()

    # For deep learning multi-table, preprocess each table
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

    # Also compute single-table metrics for each table in the set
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
        "correlation_similarity": "N/A",
        "fk_validity_rate": round(rel_metrics["fk_validity_rate"], 4) if rel_metrics["fk_validity_rate"] is not None else "N/A",
        "orphan_rows": rel_metrics["orphan_row_count"],
        "cardinality_similarity": round(rel_metrics["cardinality_similarity"], 4) if rel_metrics["cardinality_similarity"] is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
    }


def compute_aggregate_scores(results: list[dict]) -> pd.DataFrame:
    """Compute aggregate scores per method across all single-table runs."""
    df = pd.DataFrame(results)
    single = df[df["table"] != "MULTI-TABLE"].copy()

    if single.empty:
        return pd.DataFrame()

    # Convert N/A to NaN for aggregation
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

    # Compute overall quality score (weighted average of key metrics)
    agg["overall_quality"] = (
        agg["column_shapes"] * 0.30 +
        agg["correlation_similarity"] * 0.20 +
        agg["numeric_tail_recall"].fillna(0) * 0.20 +
        agg["rare_category_recall"].fillna(0) * 0.15 +
        agg["privacy_score"].fillna(0) * 0.15
    ).round(4)

    agg = agg.sort_values("overall_quality", ascending=False)
    return agg


def main():
    print("=" * 80)
    print("SYNTHETIC DATA GENERATION - CPU BENCHMARK SUITE")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    all_results = []

    # --- PHASE 1: Single-table benchmarks on Telecom DB ---
    print("\n" + "-" * 60)
    print("PHASE 1: Single-Table Benchmarks (Telecom DB)")
    print("-" * 60)

    for table_name in SINGLE_TABLE_TARGETS:
        print(f"\n  Loading {table_name}...")
        try:
            data = load_single_table(table_name)
            metadata = get_table_metadata(table_name)
        except Exception as e:
            print(f"  ERROR loading {table_name}: {e}")
            continue

        for synth in get_synthesizers():
            try:
                result = run_single_table_benchmark(synth, table_name, data, metadata)
                all_results.append(result)
                print(f"    [OK] {synth.name}: col_shapes={result['column_shapes']}, "
                      f"tail_recall={result['numeric_tail_recall']}, "
                      f"time={result['train_time_sec']}s")
            except Exception as e:
                print(f"    [FAIL] {synth.name} FAILED on {table_name}: {e}")
                traceback.print_exc()
                all_results.append({
                    "method": synth.name,
                    "table": table_name,
                    "error": str(e),
                })

    # --- PHASE 2: Single-table benchmarks on Public Dataset ---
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
            print(f"  [FAIL] {synth.name} FAILED on PUBLIC_BENCHMARK: {e}")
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
            multi_results.append({
                "method": synth.name,
                "table": "MULTI-TABLE",
                "note": "not supported",
            })
            continue
        try:
            result = run_multi_table_benchmark(synth, multi_tables, relationships)
            multi_results.append(result)
            print(f"  [OK] {synth.name}: fk_validity={result.get('fk_validity_rate', 'N/A')}, "
                  f"orphans={result.get('orphan_rows', 'N/A')}, "
                  f"time={result['train_time_sec']}s")
        except Exception as e:
            print(f"  [FAIL] {synth.name} FAILED on multi-table: {e}")
            traceback.print_exc()
            multi_results.append({
                "method": synth.name,
                "table": "MULTI-TABLE",
                "error": str(e),
            })

    # --- RESULTS ---
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    # Single-table detail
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

        # Save detail
        detail_df.to_csv(os.path.join(RESULTS_DIR, "single_table_detail.csv"), index=False)

    # Aggregate scores
    if valid_results:
        agg_df = compute_aggregate_scores(valid_results)
        print("\n-- Aggregate Scores (Single-Table, Higher = Better) --")
        print(tabulate(agg_df, headers="keys", tablefmt="grid"))
        agg_df.to_csv(os.path.join(RESULTS_DIR, "aggregate_scores.csv"))

    # Multi-table results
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

    # Errors summary
    errors = [r for r in all_results + multi_results if "error" in r]
    if errors:
        print("\n-- Errors --")
        for e in errors:
            print(f"  {e['method']} on {e['table']}: {e['error']}")

    # Final recommendation
    if valid_results:
        print("\n" + "=" * 80)
        print("RECOMMENDATION")
        print("=" * 80)
        best = agg_df.index[0] if not agg_df.empty else "N/A"
        best_score = agg_df.iloc[0]["overall_quality"] if not agg_df.empty else 0
        print(f"\n  Best overall method (CPU): {best} (score: {best_score})")
        print(f"\n  Results saved to: {RESULTS_DIR}")

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
