"""Run Phase 3 (multi-table) only."""
import sys, os, warnings
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import builtins
_original_print = builtins.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _original_print(*args, **kwargs)

import traceback, numpy as np, pandas as pd
from datetime import datetime
from tabulate import tabulate
from config import MULTI_TABLE_SUBTREE, RESULTS_DIR
from data_loader import load_multi_table
from metrics import compute_column_shapes, compute_relational_integrity, BenchmarkTimer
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

def main():
    print("=" * 80)
    print("PHASE 3: Multi-Table Relational Benchmarks")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    multi_tables = load_multi_table()
    relationships = MULTI_TABLE_SUBTREE["relationships"]
    results = []

    for synth in get_synthesizers():
        if not synth.supports_multi_table:
            print(f"  [SKIP] {synth.name}: no multi-table support")
            results.append({"method": synth.name, "note": "not supported"})
            continue

        try:
            timer = BenchmarkTimer()
            train_tables = {}
            for tname, df in multi_tables.items():
                if synth.name in DEEP_LEARNING_METHODS:
                    processed, _ = preprocess_for_deep_learning(df, tname)
                    train_tables[tname] = processed
                else:
                    train_tables[tname] = df

            print(f"  Training {synth.name}...")
            timer.start_training()
            synth.fit_multi_table(train_tables, {}, relationships)
            timer.end_training()

            print(f"  Generating...")
            timer.start_generation()
            synthetic_tables = synth.sample_multi_table()
            timer.end_generation()

            print(f"  Computing metrics...")
            rel = compute_relational_integrity(multi_tables, synthetic_tables, relationships)
            perf = timer.get_metrics()

            table_scores = []
            for tname in multi_tables:
                if tname in synthetic_tables:
                    cs = compute_column_shapes(multi_tables[tname], synthetic_tables[tname], {})
                    table_scores.append(cs)

            result = {
                "method": synth.name,
                "rows_real": sum(len(df) for df in multi_tables.values()),
                "rows_synthetic": sum(len(df) for df in synthetic_tables.values()),
                "column_shapes": round(np.mean(table_scores), 4) if table_scores else "N/A",
                "fk_validity_rate": round(rel["fk_validity_rate"], 4) if rel["fk_validity_rate"] is not None else "N/A",
                "orphan_rows": rel["orphan_row_count"],
                "cardinality_similarity": round(rel["cardinality_similarity"], 4) if rel["cardinality_similarity"] is not None else "N/A",
                "train_time_sec": perf["train_time_sec"],
                "gen_time_sec": perf["gen_time_sec"],
                "peak_memory_mb": perf["peak_memory_mb"],
            }
            results.append(result)
            print(f"  [OK] {synth.name}: fk_validity={result['fk_validity_rate']}, "
                  f"orphans={result['orphan_rows']}, time={result['train_time_sec']}s")
        except Exception as e:
            print(f"  [FAIL] {synth.name}: {e}")
            traceback.print_exc()
            results.append({"method": synth.name, "error": str(e)})

    valid = [r for r in results if "error" not in r and "note" not in r]
    if valid:
        df = pd.DataFrame(valid)
        print("\n-- Multi-Table Results --")
        print(tabulate(df, headers="keys", tablefmt="grid", showindex=False))
        df.to_csv(os.path.join(RESULTS_DIR, "multi_table_results.csv"), index=False)

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
