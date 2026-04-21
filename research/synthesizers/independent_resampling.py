"""Simple empirical resampling baseline for CPU-friendly benchmarking."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from synthesizers.base import BaseSynthesizer


class IndependentResamplingBenchmark(BaseSynthesizer):
    name = "Independent Resampling"

    def __init__(self):
        self._columns: list[str] = []
        self._dtypes: dict[str, object] = {}
        self._distributions: dict[str, dict] = {}
        self._table_models: dict[str, IndependentResamplingBenchmark] = {}
        self._relationships: list[dict] = []
        self._children_by_parent: dict[str, list[dict]] = defaultdict(list)
        self._parents_by_child: dict[str, list[dict]] = defaultdict(list)
        self._pk_by_table: dict[str, str] = {}
        self._row_counts: dict[str, int] = {}
        self._child_count_models: dict[tuple[str, str, str, str], dict] = {}
        self._table_columns_by_table: dict[str, list[str]] = {}
        self._table_dtypes_by_table: dict[str, dict[str, object]] = {}

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        self._columns = list(data.columns)
        self._dtypes = data.dtypes.to_dict()
        self._distributions = {}
        for col in self._columns:
            series = data[col]
            values = series.dropna().to_numpy(object)
            self._distributions[col] = {
                "values": values if len(values) else np.array([None], dtype=object),
                "null_rate": float(series.isna().mean()),
            }

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        out = {}
        for col in self._columns:
            dist = self._distributions[col]
            sampled = np.random.choice(dist["values"], size=n_rows, replace=True)
            series = pd.Series(sampled)
            if dist["null_rate"] > 0:
                mask = np.random.random(n_rows) < dist["null_rate"]
                series.loc[mask] = None
            out[col] = self._cast_series(col, series)
        return pd.DataFrame(out)[self._columns]

    @property
    def supports_multi_table(self) -> bool:
        return True

    def fit_multi_table(self, tables: dict[str, pd.DataFrame], metadata: dict, relationships: list[dict]) -> None:
        self._relationships = list(relationships)
        self._children_by_parent.clear()
        self._parents_by_child.clear()
        self._table_models.clear()
        self._pk_by_table.clear()
        self._row_counts = {table: len(df) for table, df in tables.items()}
        self._child_count_models.clear()
        self._table_columns_by_table = {table: list(df.columns) for table, df in tables.items()}
        self._table_dtypes_by_table = {table: df.dtypes.to_dict() for table, df in tables.items()}

        for rel in self._relationships:
            self._children_by_parent[rel["parent"]].append(rel)
            self._parents_by_child[rel["child"]].append(rel)
            self._pk_by_table.setdefault(rel["parent"], rel["parent_key"])
            self._pk_by_table.setdefault(rel["child"], rel["child_key"].replace("_ID", "_ID"))

        for table_name, df in tables.items():
            self._pk_by_table[table_name] = self._pk_by_table.get(table_name) or self._infer_primary_key(df)
            model = IndependentResamplingBenchmark()
            model.fit_single_table(df, {"primary_keys": [self._pk_by_table[table_name]]})
            self._table_models[table_name] = model

        for rel in self._relationships:
            child_df = tables[rel["child"]]
            counts = child_df.groupby(rel["child_key"]).size()
            if counts.empty:
                values = np.array([0], dtype=int)
                probs = np.array([1.0], dtype=float)
            else:
                freq = counts.value_counts(normalize=True).sort_index()
                values = freq.index.astype(int).to_numpy()
                probs = freq.values.astype(float)
            self._child_count_models[(rel["parent"], rel["child"], rel["parent_key"], rel["child_key"])] = {
                "values": values,
                "probs": probs,
            }

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        for table_name in self._topological_order():
            parent_rels = self._parents_by_child.get(table_name, [])
            if not parent_rels:
                sampled = self._table_models[table_name].sample_single_table(self._row_counts[table_name]).copy()
                pk = self._pk_by_table[table_name]
                sampled[pk] = np.arange(1, len(sampled) + 1)
            else:
                rel = parent_rels[0]
                parent_df = results[rel["parent"]]
                parent_ids = parent_df[rel["parent_key"]].tolist()
                count_model = self._child_count_models[(rel["parent"], table_name, rel["parent_key"], rel["child_key"])]
                child_counts = np.random.choice(count_model["values"], size=len(parent_ids), p=count_model["probs"]).astype(int)
                child_counts = self._align_counts_to_target(child_counts, self._row_counts[table_name])
                fk_values = []
                for pid, count in zip(parent_ids, child_counts):
                    if count > 0:
                        fk_values.extend([pid] * int(count))
                if not fk_values:
                    fk_values = list(np.random.choice(parent_ids, size=self._row_counts[table_name], replace=True))
                sampled = self._table_models[table_name].sample_single_table(len(fk_values)).copy()
                pk = self._pk_by_table[table_name]
                sampled[pk] = np.arange(1, len(sampled) + 1)
                sampled[rel["child_key"]] = fk_values[: len(sampled)]
            results[table_name] = self._cast_table(table_name, sampled[self._table_columns_by_table[table_name]])
        return results

    def _cast_series(self, col: str, series: pd.Series) -> pd.Series:
        dtype = self._dtypes[col]
        try:
            if pd.api.types.is_integer_dtype(dtype):
                return pd.to_numeric(series, errors="coerce").round().astype("Int64").astype(dtype)
            if pd.api.types.is_float_dtype(dtype):
                return pd.to_numeric(series, errors="coerce").astype(dtype)
        except Exception:
            return series
        return series.astype(object)

    def _cast_table(self, table_name: str, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for col, dtype in self._table_dtypes_by_table[table_name].items():
            if col not in result.columns:
                continue
            try:
                if pd.api.types.is_integer_dtype(dtype):
                    result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).round().astype(dtype)
                elif pd.api.types.is_float_dtype(dtype):
                    result[col] = pd.to_numeric(result[col], errors="coerce").astype(dtype)
                else:
                    result[col] = result[col].astype(object)
            except Exception:
                continue
        return result

    def _align_counts_to_target(self, counts: np.ndarray, target_total: int) -> np.ndarray:
        counts = counts.astype(int, copy=True)
        current_total = int(counts.sum())
        target_total = int(target_total)
        if len(counts) == 0 or current_total == target_total:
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
            if col.upper().endswith("_ID") and df[col].is_unique:
                return col
        for col in df.columns:
            if df[col].is_unique:
                return col
        return df.columns[0]
