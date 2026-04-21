"""Relational Bayesian baseline for CPU-friendly multi-table synthesis.

This composes the single-table Bayesian benchmark with a deterministic
relational controller:
1. Fit a single-table model per table.
2. Learn child-per-parent count distributions from the real data.
3. Sample root tables first, then children in topological order.
4. Assign synthetic PKs and valid FKs explicitly.

It is intentionally simple and fully local/CPU-friendly.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from synthesizers.base import BaseSynthesizer
from synthesizers.bayesian_net import BayesianNetBenchmark


class RelationalBayesianBenchmark(BaseSynthesizer):
    name = "Relational Bayesian"

    def __init__(self):
        self._table_models: dict[str, BayesianNetBenchmark] = {}
        self._table_columns: dict[str, list[str]] = {}
        self._table_dtypes: dict[str, dict[str, object]] = {}
        self._relationships: list[dict] = []
        self._children_by_parent: dict[str, list[dict]] = defaultdict(list)
        self._parents_by_child: dict[str, list[dict]] = defaultdict(list)
        self._pk_by_table: dict[str, str] = {}
        self._row_counts: dict[str, int] = {}
        self._child_count_models: dict[tuple[str, str, str, str], dict] = {}
        self._synthetic_tables: dict[str, pd.DataFrame] = {}

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        model = BayesianNetBenchmark()
        model.fit_single_table(data, metadata)
        self._single_model = model

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        return self._single_model.sample_single_table(n_rows)

    @property
    def supports_multi_table(self) -> bool:
        return True

    def fit_multi_table(
        self,
        tables: dict[str, pd.DataFrame],
        metadata: dict,
        relationships: list[dict],
    ) -> None:
        self._relationships = list(relationships)
        self._children_by_parent.clear()
        self._parents_by_child.clear()
        self._table_models.clear()
        self._table_columns.clear()
        self._table_dtypes.clear()
        self._pk_by_table.clear()
        self._row_counts = {table: len(df) for table, df in tables.items()}
        self._child_count_models.clear()

        for rel in self._relationships:
            self._children_by_parent[rel["parent"]].append(rel)
            self._parents_by_child[rel["child"]].append(rel)
            self._pk_by_table.setdefault(rel["parent"], rel["parent_key"])
            self._pk_by_table.setdefault(rel["child"], f"{rel['child']}_PK_PLACEHOLDER")

        # Detect PKs heuristically for roots or leaf tables where not supplied.
        for table_name, df in tables.items():
            if self._pk_by_table.get(table_name, "").endswith("_PK_PLACEHOLDER"):
                self._pk_by_table[table_name] = self._infer_primary_key(df)
            elif table_name not in self._pk_by_table:
                self._pk_by_table[table_name] = self._infer_primary_key(df)

            self._table_columns[table_name] = list(df.columns)
            self._table_dtypes[table_name] = df.dtypes.to_dict()

            metadata = {"primary_keys": [self._pk_by_table[table_name]]}
            model = BayesianNetBenchmark()
            model.fit_single_table(df, metadata)
            self._table_models[table_name] = model

        # Learn child-per-parent count distributions.
        for rel in self._relationships:
            parent = rel["parent"]
            child = rel["child"]
            parent_key = rel["parent_key"]
            child_key = rel["child_key"]

            child_df = tables[child]
            counts = child_df.groupby(child_key).size()
            if counts.empty:
                values = np.array([0], dtype=int)
                probs = np.array([1.0], dtype=float)
            else:
                freq = counts.value_counts(normalize=True).sort_index()
                values = freq.index.astype(int).to_numpy()
                probs = freq.values.astype(float)

            self._child_count_models[(parent, child, parent_key, child_key)] = {
                "values": values,
                "probs": probs,
                "mean": float(counts.mean()) if not counts.empty else 0.0,
            }

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        self._synthetic_tables = {}
        order = self._topological_order()

        for table_name in order:
            parent_rels = self._parents_by_child.get(table_name, [])
            if not parent_rels:
                self._synthetic_tables[table_name] = self._sample_root_table(table_name)
            else:
                self._synthetic_tables[table_name] = self._sample_child_table(table_name, parent_rels[0])

        return self._synthetic_tables

    def _sample_root_table(self, table_name: str) -> pd.DataFrame:
        n_rows = self._row_counts[table_name]
        sampled = self._table_models[table_name].sample_single_table(n_rows)
        sampled = sampled.copy()
        pk = self._pk_by_table[table_name]
        sampled[pk] = np.arange(1, n_rows + 1)
        return self._cast_columns(table_name, sampled[self._table_columns[table_name]])

    def _sample_child_table(self, table_name: str, rel: dict) -> pd.DataFrame:
        parent = rel["parent"]
        parent_key = rel["parent_key"]
        child_key = rel["child_key"]
        parent_df = self._synthetic_tables[parent]
        parent_ids = parent_df[parent_key].tolist()

        model_key = (parent, table_name, parent_key, child_key)
        count_model = self._child_count_models[model_key]
        child_counts = np.random.choice(
            count_model["values"],
            size=len(parent_ids),
            p=count_model["probs"],
        ).astype(int)
        child_counts = self._align_counts_to_target(child_counts, self._row_counts.get(table_name, int(child_counts.sum())))

        fk_values = []
        for pid, count in zip(parent_ids, child_counts):
            if count > 0:
                fk_values.extend([pid] * int(count))

        target_rows = len(fk_values)
        if target_rows == 0:
            target_rows = self._row_counts.get(table_name, 0)
            fk_values = list(np.random.choice(parent_ids, size=target_rows, replace=True)) if parent_ids else []

        sampled = self._table_models[table_name].sample_single_table(target_rows).copy()
        pk = self._pk_by_table[table_name]
        sampled[pk] = np.arange(1, target_rows + 1)
        sampled[child_key] = fk_values[:target_rows]
        return self._cast_columns(table_name, sampled[self._table_columns[table_name]])

    def _topological_order(self) -> list[str]:
        all_tables = set(self._table_models.keys())
        indegree = {table: 0 for table in all_tables}
        for rel in self._relationships:
            indegree[rel["child"]] += 1

        queue = deque(sorted([table for table, degree in indegree.items() if degree == 0]))
        order = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for rel in self._children_by_parent.get(node, []):
                child = rel["child"]
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        return order

    def _infer_primary_key(self, df: pd.DataFrame) -> str:
        for col in df.columns:
            upper = col.upper()
            if upper.endswith("_ID") and df[col].is_unique:
                return col
        for col in df.columns:
            if df[col].is_unique:
                return col
        return df.columns[0]

    def _cast_columns(self, table_name: str, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for col, dtype in self._table_dtypes[table_name].items():
            if col not in result.columns:
                continue
            try:
                if pd.api.types.is_integer_dtype(dtype):
                    result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).round().astype(dtype)
                elif pd.api.types.is_float_dtype(dtype):
                    result[col] = pd.to_numeric(result[col], errors="coerce").astype(dtype)
                else:
                    result[col] = result[col].astype("object")
            except Exception:
                continue
        return result

    def _align_counts_to_target(self, counts: np.ndarray, target_total: int) -> np.ndarray:
        """Rescale sampled child counts to match the real row count exactly."""
        counts = counts.astype(int, copy=True)
        current_total = int(counts.sum())
        target_total = int(target_total)

        if len(counts) == 0:
            return counts
        if current_total == target_total:
            return counts

        if current_total > 0:
            scaled = np.floor(counts * (target_total / current_total)).astype(int)
        else:
            scaled = np.zeros_like(counts)

        remainder = target_total - int(scaled.sum())
        if remainder > 0:
            probs = counts / counts.sum() if counts.sum() > 0 else np.full(len(counts), 1 / len(counts))
            picks = np.random.choice(len(counts), size=remainder, p=probs)
            for idx in picks:
                scaled[idx] += 1
        elif remainder < 0:
            removable = np.where(scaled > 0)[0]
            while remainder < 0 and len(removable) > 0:
                idx = np.random.choice(removable)
                scaled[idx] -= 1
                remainder += 1
                removable = np.where(scaled > 0)[0]

        return scaled
