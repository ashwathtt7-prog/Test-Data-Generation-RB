"""Run Phase 3 multi-table for Gaussian Copula only (top performer with multi-table support)."""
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


def main():
    print("=" * 80)
    print("PHASE 3: Multi-Table (Gaussian Copula only - top CPU method with multi-table)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Use preprocessed tables to avoid the 1M+ column explosion
    multi_tables = load_multi_table()

    # Drop high-cardinality text columns to keep HMA feasible
    for tname in multi_tables:
        df = multi_tables[tname]
        for col in list(df.select_dtypes(include=['object']).columns):
            if df[col].nunique() > 50:
                multi_tables[tname] = df.drop(columns=[col])
                df = multi_tables[tname]
                print(f"  Dropped {tname}.{col} (cardinality={df[col].nunique() if col in df.columns else 'dropped'})")

    relationships = MULTI_TABLE_SUBTREE["relationships"]

    synth = GaussianCopulaBenchmark()
    timer = BenchmarkTimer()

    try:
        print(f"\n  Training Gaussian Copula HMA...")
        for tname, df in multi_tables.items():
            print(f"    {tname}: {len(df)} rows, {len(df.columns)} cols")

        timer.start_training()
        synth.fit_multi_table(multi_tables, {}, relationships)
        timer.end_training()

        print(f"  Generating multi-table synthetic data...")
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
                print(f"    {tname}: col_shapes={cs:.4f}, "
                      f"real={len(multi_tables[tname])} rows, "
                      f"synth={len(synthetic_tables[tname])} rows")

        result = {
            "method": "Gaussian Copula (HMA)",
            "rows_real": sum(len(df) for df in multi_tables.values()),
            "rows_synthetic": sum(len(df) for df in synthetic_tables.values()),
            "avg_column_shapes": round(np.mean(table_scores), 4),
            "fk_validity_rate": round(rel["fk_validity_rate"], 4) if rel["fk_validity_rate"] is not None else "N/A",
            "orphan_rows": rel["orphan_row_count"],
            "cardinality_similarity": round(rel["cardinality_similarity"], 4) if rel["cardinality_similarity"] is not None else "N/A",
            "train_time_sec": perf["train_time_sec"],
            "gen_time_sec": perf["gen_time_sec"],
            "peak_memory_mb": perf["peak_memory_mb"],
        }

        print(f"\n  [OK] Gaussian Copula HMA:")
        for k, v in result.items():
            print(f"    {k}: {v}")

        pd.DataFrame([result]).to_csv(os.path.join(RESULTS_DIR, "multi_table_results.csv"), index=False)

    except Exception as e:
        print(f"  [FAIL] {e}")
        traceback.print_exc()

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
