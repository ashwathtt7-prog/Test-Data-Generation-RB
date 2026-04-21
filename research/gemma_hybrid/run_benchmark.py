from __future__ import annotations

import os
import sys
import warnings
import importlib.util

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(RESEARCH_DIR)

if RESEARCH_DIR not in sys.path:
    sys.path.insert(0, RESEARCH_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from tabulate import tabulate

from gemma_hybrid.hybrid_synthesizer import GemmaHybridBenchmark


def _load_local_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


research_config = _load_local_module("research_config", os.path.join(RESEARCH_DIR, "config.py"))
sys.modules["config"] = research_config
research_data_loader = _load_local_module("research_data_loader", os.path.join(RESEARCH_DIR, "data_loader.py"))
research_metrics = _load_local_module("research_metrics", os.path.join(RESEARCH_DIR, "metrics.py"))

MULTI_TABLE_SUBTREE = research_config.MULTI_TABLE_SUBTREE
RESULTS_DIR = research_config.RESULTS_DIR
SAMPLE_FRACTION = research_config.SAMPLE_FRACTION
SINGLE_TABLE_TARGETS = research_config.SINGLE_TABLE_TARGETS

generate_public_benchmark_dataset = research_data_loader.generate_public_benchmark_dataset
get_table_metadata = research_data_loader.get_table_metadata
load_multi_table = research_data_loader.load_multi_table
load_single_table = research_data_loader.load_single_table

BenchmarkTimer = research_metrics.BenchmarkTimer
compute_column_shapes = research_metrics.compute_column_shapes
compute_correlation_similarity = research_metrics.compute_correlation_similarity
compute_edge_case_preservation = research_metrics.compute_edge_case_preservation
compute_privacy_score = research_metrics.compute_privacy_score
compute_relational_integrity = research_metrics.compute_relational_integrity


GEMMA_RESULTS_DIR = os.path.join(RESULTS_DIR, "gemma_hybrid")
os.makedirs(GEMMA_RESULTS_DIR, exist_ok=True)


def run_single_table_benchmark(synth, table_name: str, data: pd.DataFrame, metadata: dict) -> tuple[dict, pd.DataFrame]:
    n_rows = int(len(data) * SAMPLE_FRACTION)
    timer = BenchmarkTimer()
    timer.start_training()
    synth.fit_single_table(data, metadata)
    timer.end_training()

    timer.start_generation()
    synthetic = synth.sample_single_table(n_rows)
    timer.end_generation()

    edge_cases = compute_edge_case_preservation(data, synthetic)
    perf = timer.get_metrics()
    router = synth.get_router_stats()
    result = {
        "method": synth.name,
        "table": table_name,
        "rows_real": len(data),
        "rows_synthetic": len(synthetic),
        "column_shapes": round(compute_column_shapes(data, synthetic, metadata), 4),
        "correlation_similarity": round(compute_correlation_similarity(data, synthetic), 4),
        "numeric_tail_recall": round(edge_cases["numeric_tail_recall"], 4) if edge_cases["numeric_tail_recall"] is not None else "N/A",
        "rare_category_recall": round(edge_cases["rare_category_recall"], 4) if edge_cases["rare_category_recall"] is not None else "N/A",
        "null_pattern_similarity": round(edge_cases["null_pattern_similarity"], 4) if edge_cases["null_pattern_similarity"] is not None else "N/A",
        "privacy_score": round(compute_privacy_score(data, synthetic), 4) if compute_privacy_score(data, synthetic) is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
        "gemma_calls": router["gemma_calls"],
        "cache_hits": router["cache_hits"],
        "heuristic_hits": router["heuristic_hits"],
    }
    return result, synthetic


def run_multi_table_benchmark(synth, tables: dict, relationships: list) -> tuple[dict, list[dict], dict[str, pd.DataFrame]]:
    timer = BenchmarkTimer()
    timer.start_training()
    synth.fit_multi_table(tables, {}, relationships)
    timer.end_training()

    timer.start_generation()
    synthetic_tables = synth.sample_multi_table()
    timer.end_generation()

    perf = timer.get_metrics()
    rel_metrics = compute_relational_integrity(tables, synthetic_tables, relationships)
    router = synth.get_router_stats()

    per_table = []
    table_scores = []
    for table_name, real_df in tables.items():
        synthetic_df = synthetic_tables[table_name]
        table_scores.append(compute_column_shapes(real_df, synthetic_df, {}))
        edge = compute_edge_case_preservation(real_df, synthetic_df)
        per_table.append({
            "method": synth.name,
            "table": table_name,
            "rows_real": len(real_df),
            "rows_synthetic": len(synthetic_df),
            "column_shapes": round(compute_column_shapes(real_df, synthetic_df, {}), 4),
            "correlation_similarity": round(compute_correlation_similarity(real_df, synthetic_df), 4),
            "numeric_tail_recall": round(edge["numeric_tail_recall"], 4) if edge["numeric_tail_recall"] is not None else "N/A",
        })

    summary = {
        "method": synth.name,
        "table": "MULTI-TABLE",
        "rows_real": sum(len(df) for df in tables.values()),
        "rows_synthetic": sum(len(df) for df in synthetic_tables.values()),
        "avg_column_shapes": round(sum(table_scores) / len(table_scores), 4),
        "fk_validity_rate": round(rel_metrics["fk_validity_rate"], 4) if rel_metrics["fk_validity_rate"] is not None else "N/A",
        "orphan_rows": rel_metrics["orphan_row_count"],
        "cardinality_similarity": round(rel_metrics["cardinality_similarity"], 4) if rel_metrics["cardinality_similarity"] is not None else "N/A",
        "train_time_sec": perf["train_time_sec"],
        "gen_time_sec": perf["gen_time_sec"],
        "peak_memory_mb": perf["peak_memory_mb"],
        "gemma_calls": router["gemma_calls"],
        "cache_hits": router["cache_hits"],
        "heuristic_hits": router["heuristic_hits"],
    }
    return summary, per_table, synthetic_tables


def main() -> None:
    cache_path = os.path.join(GEMMA_RESULTS_DIR, "semantic_cache.json")

    single_results = []
    single_exports = {}
    for table_name in SINGLE_TABLE_TARGETS:
        synth = GemmaHybridBenchmark(cache_path=cache_path)
        data = load_single_table(table_name)
        metadata = get_table_metadata(table_name)
        result, synthetic = run_single_table_benchmark(synth, table_name, data, metadata)
        single_results.append(result)
        single_exports[table_name] = synthetic

    public_synth = GemmaHybridBenchmark(cache_path=cache_path)
    public_data = generate_public_benchmark_dataset()
    public_metadata = {"primary_keys": [], "columns": {}, "foreign_keys": []}
    public_result, public_synthetic = run_single_table_benchmark(public_synth, "PUBLIC_BENCHMARK", public_data, public_metadata)
    single_results.append(public_result)
    single_exports["PUBLIC_BENCHMARK"] = public_synthetic

    multi_synth = GemmaHybridBenchmark(cache_path=cache_path)
    multi_tables = load_multi_table()
    multi_summary, multi_detail, multi_exports = run_multi_table_benchmark(
        multi_synth,
        multi_tables,
        MULTI_TABLE_SUBTREE["relationships"],
    )

    single_df = pd.DataFrame(single_results)
    single_df.to_csv(os.path.join(GEMMA_RESULTS_DIR, "gemma_hybrid_single_table_detail.csv"), index=False)
    multi_detail_df = pd.DataFrame(multi_detail)
    multi_detail_df.to_csv(os.path.join(GEMMA_RESULTS_DIR, "gemma_hybrid_multi_table_detail.csv"), index=False)
    pd.DataFrame([multi_summary]).to_csv(os.path.join(GEMMA_RESULTS_DIR, "gemma_hybrid_multi_table_summary.csv"), index=False)

    for table_name, synthetic in single_exports.items():
        synthetic.head(50).to_csv(os.path.join(GEMMA_RESULTS_DIR, f"{table_name}_head.csv"), index=False)

    multi_export_dir = os.path.join(GEMMA_RESULTS_DIR, "multi_table_output")
    os.makedirs(multi_export_dir, exist_ok=True)
    for table_name, synthetic in multi_exports.items():
        synthetic.to_csv(os.path.join(multi_export_dir, f"{table_name}.csv"), index=False)

    print("\nGEMMA HYBRID SINGLE-TABLE")
    print(tabulate(single_df, headers="keys", tablefmt="grid", showindex=False))
    print("\nGEMMA HYBRID MULTI-TABLE")
    print(tabulate(pd.DataFrame([multi_summary]), headers="keys", tablefmt="grid", showindex=False))


if __name__ == "__main__":
    main()
