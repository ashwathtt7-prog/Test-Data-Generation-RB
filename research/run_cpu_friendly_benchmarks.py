"""Benchmark the practical CPU-friendly synthesis methods."""

import os
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import builtins
_original_print = builtins.print


def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _original_print(*args, **kwargs)


import traceback
import numpy as np
import pandas as pd
from datetime import datetime
from tabulate import tabulate

from config import SINGLE_TABLE_TARGETS, MULTI_TABLE_SUBTREE, RESULTS_DIR, SAMPLE_FRACTION
from data_loader import load_single_table, load_multi_table, get_table_metadata, generate_public_benchmark_dataset
from metrics import (
    compute_column_shapes,
    compute_correlation_similarity,
    compute_edge_case_preservation,
    compute_privacy_score,
    compute_relational_integrity,
    BenchmarkTimer,
)
from synthesizers.independent_resampling import IndependentResamplingBenchmark
from synthesizers.bayesian_net import BayesianNetBenchmark
from synthesizers.relational_bayesian import RelationalBayesianBenchmark
from synthesizers.sequential_cart import SequentialCARTBenchmark
from synthesizers.gaussian_copula import GaussianCopulaBenchmark


def get_single_table_synths():
    return [
        IndependentResamplingBenchmark(),
        BayesianNetBenchmark(),
        SequentialCARTBenchmark(),
        GaussianCopulaBenchmark(),
        RelationalBayesianBenchmark(),
    ]


def get_multi_table_synths():
    return [
        IndependentResamplingBenchmark(),
        SequentialCARTBenchmark(),
        RelationalBayesianBenchmark(),
    ]


def run_single_table_benchmark(synth, table_name: str, data: pd.DataFrame, metadata: dict) -> dict:
    n_rows = int(len(data) * SAMPLE_FRACTION)
    timer = BenchmarkTimer()

    print(f"    Training {synth.name} on {table_name} ({len(data)} rows, {len(data.columns)} cols)...")
    timer.start_training()
    synth.fit_single_table(data, metadata)
    timer.end_training()

    print(f"    Generating {n_rows} synthetic rows...")
    timer.start_generation()
    synthetic = synth.sample_single_table(n_rows)
    timer.end_generation()

    print("    Computing metrics...")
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


def run_multi_table_benchmark(synth, tables: dict, relationships: list) -> tuple[dict, list[dict]]:
    timer = BenchmarkTimer()
    print(f"    Training {synth.name} on multi-table ({', '.join(tables.keys())})...")
    timer.start_training()
    synth.fit_multi_table(tables, {}, relationships)
    timer.end_training()

    print("    Generating multi-table synthetic data...")
    timer.start_generation()
    synthetic_tables = synth.sample_multi_table()
    timer.end_generation()

    print("    Computing relational metrics...")
    rel_metrics = compute_relational_integrity(tables, synthetic_tables, relationships)
    perf = timer.get_metrics()

    table_scores = []
    per_table = []
    for tname in tables:
        if tname in synthetic_tables:
            cs = compute_column_shapes(tables[tname], synthetic_tables[tname], {})
            corr = compute_correlation_similarity(tables[tname], synthetic_tables[tname])
            edge = compute_edge_case_preservation(tables[tname], synthetic_tables[tname])
            table_scores.append(cs)
            per_table.append({
                "method": synth.name,
                "table": tname,
                "rows_real": len(tables[tname]),
                "rows_synthetic": len(synthetic_tables[tname]),
                "column_shapes": round(cs, 4),
                "correlation_similarity": round(corr, 4),
                "numeric_tail_recall": round(edge["numeric_tail_recall"], 4) if edge["numeric_tail_recall"] is not None else "N/A",
            })

    return ({
        "method": synth.name,
        "table": "MULTI-TABLE",
        "rows_real": sum(len(df) for df in tables.values()),
        "rows_synthetic": sum(len(df) for df in synthetic_tables.values()),
        "avg_column_shapes": round(np.mean(table_scores), 4) if table_scores else "N/A",
        "fk_validity_rate": round(rel_metrics["fk_validity_rate"], 4) if rel_metrics["fk_validity_rate"] is not None else "N/A",
        "orphan_rows": rel_metrics["orphan_row_count"],
        "cardinality_similarity": round(rel_metrics["cardinality_similarity"], 4) if rel_metrics["cardinality_similarity"] is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
    }, per_table)


def aggregate_single(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    metric_cols = ["column_shapes", "correlation_similarity", "numeric_tail_recall",
                   "rare_category_recall", "null_pattern_similarity", "privacy_score",
                   "train_time_sec", "gen_time_sec", "peak_memory_mb"]
    for col in metric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    agg = df.groupby("method").agg({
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
        agg["column_shapes"] * 0.30
        + agg["correlation_similarity"] * 0.20
        + agg["numeric_tail_recall"].fillna(0) * 0.20
        + agg["rare_category_recall"].fillna(0) * 0.15
        + agg["privacy_score"].fillna(0) * 0.15
    ).round(4)
    return agg.sort_values("overall_quality", ascending=False)


def main():
    print("=" * 80)
    print("CPU-FRIENDLY SYNTHESIS BENCHMARK")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    single_results = []
    multi_results = []
    multi_detail = []

    print("\n" + "-" * 60)
    print("PHASE 1: Single-Table Benchmarks (Telecom DB)")
    print("-" * 60)
    for table_name in SINGLE_TABLE_TARGETS:
        print(f"\n  Loading {table_name}...")
        data = load_single_table(table_name)
        metadata = get_table_metadata(table_name)
        for synth in get_single_table_synths():
            try:
                result = run_single_table_benchmark(synth, table_name, data, metadata)
                single_results.append(result)
                print(f"    [OK] {synth.name}: col_shapes={result['column_shapes']}, tail={result['numeric_tail_recall']}, time={result['train_time_sec']}s")
            except Exception as exc:
                print(f"    [FAIL] {synth.name} on {table_name}: {exc}")
                traceback.print_exc()

    print("\n" + "-" * 60)
    print("PHASE 2: Single-Table Benchmarks (Public Benchmark Dataset)")
    print("-" * 60)
    public_data = generate_public_benchmark_dataset()
    public_metadata = {"primary_keys": [], "columns": {}, "foreign_keys": []}
    for synth in get_single_table_synths():
        try:
            result = run_single_table_benchmark(synth, "PUBLIC_BENCHMARK", public_data, public_metadata)
            single_results.append(result)
            print(f"    [OK] {synth.name}: col_shapes={result['column_shapes']}, tail={result['numeric_tail_recall']}, time={result['train_time_sec']}s")
        except Exception as exc:
            print(f"    [FAIL] {synth.name} on PUBLIC_BENCHMARK: {exc}")
            traceback.print_exc()

    print("\n" + "-" * 60)
    print("PHASE 3: Multi-Table Benchmarks (Telecom DB)")
    print("-" * 60)
    multi_tables = load_multi_table()
    relationships = MULTI_TABLE_SUBTREE["relationships"]
    for synth in get_multi_table_synths():
        try:
            summary, per_table = run_multi_table_benchmark(synth, multi_tables, relationships)
            multi_results.append(summary)
            multi_detail.extend(per_table)
            print(f"    [OK] {synth.name}: fk={summary['fk_validity_rate']}, card={summary['cardinality_similarity']}, time={summary['train_time_sec']}s")
        except Exception as exc:
            print(f"    [FAIL] {synth.name} on multi-table: {exc}")
            traceback.print_exc()

    single_df = pd.DataFrame(single_results)
    single_df.to_csv(os.path.join(RESULTS_DIR, "cpu_friendly_single_table_detail.csv"), index=False)
    multi_df = pd.DataFrame(multi_results)
    multi_df.to_csv(os.path.join(RESULTS_DIR, "cpu_friendly_multi_table_summary.csv"), index=False)
    multi_detail_df = pd.DataFrame(multi_detail)
    multi_detail_df.to_csv(os.path.join(RESULTS_DIR, "cpu_friendly_multi_table_detail.csv"), index=False)

    agg = aggregate_single(single_results)
    agg.to_csv(os.path.join(RESULTS_DIR, "cpu_friendly_aggregate_scores.csv"))

    print("\n" + "=" * 80)
    print("CPU-FRIENDLY SINGLE-TABLE AGGREGATE")
    print("=" * 80)
    print(tabulate(agg.reset_index(), headers="keys", tablefmt="grid", showindex=False))

    print("\n" + "=" * 80)
    print("CPU-FRIENDLY MULTI-TABLE SUMMARY")
    print("=" * 80)
    print(tabulate(multi_df, headers="keys", tablefmt="grid", showindex=False))

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
