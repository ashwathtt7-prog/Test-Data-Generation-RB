"""
Test and benchmark the RelationalBayesian method on the telecom database.
Tests both multi-table (primary use case) and single-table quality.
"""
import sys, os, warnings, traceback
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import builtins
_orig_print = builtins.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _orig_print(*args, **kwargs)

import numpy as np
import pandas as pd
from datetime import datetime
from tabulate import tabulate

from config import MULTI_TABLE_SUBTREE, RESULTS_DIR
from data_loader import load_single_table, load_multi_table, get_table_metadata
from metrics import (
    compute_column_shapes,
    compute_correlation_similarity,
    compute_edge_case_preservation,
    compute_privacy_score,
    compute_relational_integrity,
    BenchmarkTimer,
)
from synthesizers.relational_bayesian import RelationalBayesianBenchmark

SEPARATOR = "-" * 70


def run_single_table_test(table_name: str, data: pd.DataFrame, metadata: dict) -> dict:
    synth = RelationalBayesianBenchmark()
    timer = BenchmarkTimer()
    n_rows = len(data)

    print(f"    Training on {table_name} ({n_rows} rows, {len(data.columns)} cols)...")
    timer.start_training()
    synth.fit_single_table(data, metadata)
    timer.end_training()

    print(f"    Generating {n_rows} synthetic rows...")
    timer.start_generation()
    synthetic = synth.sample_single_table(n_rows)
    timer.end_generation()

    col_shapes   = compute_column_shapes(data, synthetic, metadata)
    corr_sim     = compute_correlation_similarity(data, synthetic)
    edge         = compute_edge_case_preservation(data, synthetic)
    privacy      = compute_privacy_score(data, synthetic)
    perf         = timer.get_metrics()

    return {
        "table"               : table_name,
        "rows_real"           : n_rows,
        "rows_synthetic"      : len(synthetic),
        "column_shapes"       : round(col_shapes, 4),
        "correlation_sim"     : round(corr_sim, 4),
        "numeric_tail_recall" : round(edge["numeric_tail_recall"], 4) if edge["numeric_tail_recall"] is not None else "N/A",
        "rare_cat_recall"     : round(edge["rare_category_recall"], 4) if edge["rare_category_recall"] is not None else "N/A",
        "null_pattern_sim"    : round(edge["null_pattern_similarity"], 4) if edge["null_pattern_similarity"] is not None else "N/A",
        "privacy_score"       : round(privacy, 4) if privacy is not None else "N/A",
        "train_time_sec"      : perf["train_time_sec"],
        "gen_time_sec"        : perf["gen_time_sec"],
        "peak_mem_mb"         : perf["peak_memory_mb"],
    }


def run_multi_table_test(tables: dict, relationships: list) -> dict:
    synth = RelationalBayesianBenchmark()
    timer = BenchmarkTimer()

    print(f"    Tables: {list(tables.keys())}")
    for t, df in tables.items():
        print(f"      {t}: {len(df)} rows, {len(df.columns)} cols")

    print("\n    Fitting per-table Bayesian models + learning FK count distributions...")
    timer.start_training()
    synth.fit_multi_table(tables, {}, relationships)
    timer.end_training()

    print(f"    Generating synthetic multi-table data...")
    timer.start_generation()
    synth_tables = synth.sample_multi_table()
    timer.end_generation()

    perf = timer.get_metrics()

    print(f"\n    --- Per-table column shape scores ---")
    table_scores = {}
    for tname in tables:
        if tname in synth_tables:
            cs = compute_column_shapes(tables[tname], synth_tables[tname], {})
            cr = compute_correlation_similarity(tables[tname], synth_tables[tname])
            ec = compute_edge_case_preservation(tables[tname], synth_tables[tname])
            table_scores[tname] = {
                "col_shapes": round(cs, 4),
                "corr_sim"  : round(cr, 4),
                "tail_recall": round(ec["numeric_tail_recall"], 4) if ec["numeric_tail_recall"] is not None else "N/A",
                "real_rows" : len(tables[tname]),
                "synth_rows": len(synth_tables[tname]),
            }
            print(f"      {tname}: col_shapes={cs:.4f}, corr_sim={cr:.4f}, "
                  f"tail_recall={ec['numeric_tail_recall']}, "
                  f"real={len(tables[tname])} -> synth={len(synth_tables[tname])}")

    print(f"\n    --- Relational integrity ---")
    rel_metrics = compute_relational_integrity(tables, synth_tables, relationships)
    print(f"      FK validity rate  : {rel_metrics['fk_validity_rate']}")
    print(f"      Orphan rows       : {rel_metrics['orphan_row_count']}")
    print(f"      Cardinality sim   : {rel_metrics['cardinality_similarity']}")

    avg_col_shapes = round(np.mean([v["col_shapes"] for v in table_scores.values()]), 4) if table_scores else "N/A"
    avg_corr_sim   = round(np.mean([v["corr_sim"]   for v in table_scores.values()]), 4) if table_scores else "N/A"

    return {
        "multi_table_result"  : True,
        "tables_tested"       : list(tables.keys()),
        "avg_column_shapes"   : avg_col_shapes,
        "avg_correlation_sim" : avg_corr_sim,
        "fk_validity_rate"    : rel_metrics["fk_validity_rate"],
        "orphan_rows"         : rel_metrics["orphan_row_count"],
        "cardinality_sim"     : rel_metrics["cardinality_similarity"],
        "total_real_rows"     : sum(len(df) for df in tables.values()),
        "total_synth_rows"    : sum(len(df) for df in synth_tables.values()),
        "train_time_sec"      : perf["train_time_sec"],
        "gen_time_sec"        : perf["gen_time_sec"],
        "peak_mem_mb"         : perf["peak_memory_mb"],
        "per_table"           : table_scores,
    }


def main():
    print("=" * 70)
    print("RELATIONAL BAYESIAN - FULL BENCHMARK")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ── PART 1: Single-table quality across representative tables ──────────
    print(f"\n{SEPARATOR}")
    print("PART 1: Single-Table Quality (5 representative tables)")
    print(SEPARATOR)

    single_table_targets = [
        "SVC_PLAN_REF",   # reference (20 rows)
        "CUST_MSTR",      # entity (5000 rows)
        "SUBSCR_ACCT",    # entity (8000 rows)
        "PYMT",           # event (12000 rows)
        "CDR_REC",        # event (30000 rows)
    ]
    single_results = []
    for tname in single_table_targets:
        print(f"\n  Table: {tname}")
        try:
            data     = load_single_table(tname)
            metadata = get_table_metadata(tname)
            result   = run_single_table_test(tname, data, metadata)
            single_results.append(result)
            print(f"    [OK] col_shapes={result['column_shapes']}, "
                  f"tail_recall={result['numeric_tail_recall']}, "
                  f"train={result['train_time_sec']}s")
        except Exception as e:
            print(f"    [FAIL] {e}")
            traceback.print_exc()

    if single_results:
        print(f"\n{'=' * 70}")
        print("SINGLE-TABLE RESULTS SUMMARY")
        print("=" * 70)
        st_df = pd.DataFrame(single_results)
        print(tabulate(st_df, headers="keys", tablefmt="grid", showindex=False))

        # Aggregate
        num_cols = ["column_shapes","correlation_sim","numeric_tail_recall",
                    "rare_cat_recall","null_pattern_sim","privacy_score",
                    "train_time_sec","gen_time_sec","peak_mem_mb"]
        for c in num_cols:
            if c in st_df.columns:
                st_df[c] = pd.to_numeric(st_df[c], errors="coerce")
        print(f"\n  Avg column_shapes      : {st_df['column_shapes'].mean():.4f}")
        print(f"  Avg correlation_sim    : {st_df['correlation_sim'].mean():.4f}")
        print(f"  Avg numeric_tail_recall: {st_df['numeric_tail_recall'].mean():.4f}")
        print(f"  Total train time       : {st_df['train_time_sec'].sum():.2f}s")
        print(f"  Total gen time         : {st_df['gen_time_sec'].sum():.2f}s")
        print(f"  Peak memory            : {st_df['peak_mem_mb'].max():.1f} MB")

        st_df.to_csv(os.path.join(RESULTS_DIR, "relational_bayesian_single_table.csv"), index=False)

    # ── PART 2: Multi-table test on Customer→Billing→Invoice→LineItems ────
    print(f"\n{SEPARATOR}")
    print("PART 2: Multi-Table Test")
    print("  Schema: CUST_MSTR -> BLNG_ACCT -> INVC -> INVC_LN_ITEM")
    print(SEPARATOR)

    try:
        multi_tables  = load_multi_table()
        relationships = MULTI_TABLE_SUBTREE["relationships"]
        multi_result  = run_multi_table_test(multi_tables, relationships)

        print(f"\n  [OK] Multi-table synthesis complete")
        print(f"  Avg column shapes   : {multi_result['avg_column_shapes']}")
        print(f"  Avg correlation sim : {multi_result['avg_correlation_sim']}")
        print(f"  FK validity rate    : {multi_result['fk_validity_rate']}")
        print(f"  Orphan rows         : {multi_result['orphan_rows']}")
        print(f"  Cardinality sim     : {multi_result['cardinality_sim']}")
        print(f"  Train time          : {multi_result['train_time_sec']}s")
        print(f"  Gen time            : {multi_result['gen_time_sec']}s")

        per_table_rows = [
            {
                "table"      : tname,
                "real_rows"  : v["real_rows"],
                "synth_rows" : v["synth_rows"],
                "col_shapes" : v["col_shapes"],
                "corr_sim"   : v["corr_sim"],
                "tail_recall": v["tail_recall"],
            }
            for tname, v in multi_result["per_table"].items()
        ]
        if per_table_rows:
            print(f"\n  Per-table breakdown:")
            print(tabulate(per_table_rows, headers="keys", tablefmt="grid", showindex=False))

        pd.DataFrame(per_table_rows).to_csv(
            os.path.join(RESULTS_DIR, "relational_bayesian_multi_table.csv"), index=False
        )

    except Exception as e:
        print(f"  [FAIL] Multi-table test: {e}")
        traceback.print_exc()

    # ── PART 3: Comparison against previously benchmarked methods ─────────
    print(f"\n{SEPARATOR}")
    print("PART 3: Final Comparison vs Previously Benchmarked Methods")
    print(SEPARATOR)

    # Phase 1+2 results from earlier run (5 telecom tables + 1 public benchmark)
    comparison = [
        {"Method": "Bayesian Network (single-table)", "Avg Col Shapes": 0.8841, "Tail Recall": 0.9454, "Multi-table": "No",  "Total Train(s)": 0.89,     "Peak Mem MB": 30},
        {"Method": "Gaussian Copula",                 "Avg Col Shapes": 0.7340, "Tail Recall": 0.8389, "Multi-table": "Yes", "Total Train(s)": 166.35,    "Peak Mem MB": 150},
        {"Method": "CTGAN",                           "Avg Col Shapes": 0.5920, "Tail Recall": 0.7665, "Multi-table": "Yes", "Total Train(s)": 3247.44,   "Peak Mem MB": 700},
        {"Method": "TVAE",                            "Avg Col Shapes": 0.4733, "Tail Recall": 0.5387, "Multi-table": "Yes", "Total Train(s)": 658.92,    "Peak Mem MB": 300},
    ]

    if single_results:
        rb_df    = pd.DataFrame(single_results)
        for c in ["column_shapes","numeric_tail_recall","train_time_sec","peak_mem_mb"]:
            rb_df[c] = pd.to_numeric(rb_df[c], errors="coerce")

        comparison.append({
            "Method"         : "Relational Bayesian (NEW)",
            "Avg Col Shapes" : round(rb_df["column_shapes"].mean(), 4),
            "Tail Recall"    : round(rb_df["numeric_tail_recall"].mean(), 4),
            "Multi-table"    : "Yes (native FK wiring)",
            "Total Train(s)" : round(rb_df["train_time_sec"].sum(), 2),
            "Peak Mem MB"    : round(rb_df["peak_mem_mb"].max(), 1),
        })

    print(tabulate(comparison, headers="keys", tablefmt="grid", showindex=False))

    print(f"\n{'=' * 70}")
    print("DONE")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
