from __future__ import annotations

import os
import sys
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(RESEARCH_DIR)

if RESEARCH_DIR not in sys.path:
    sys.path.insert(0, RESEARCH_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from synthesizers.base import BaseSynthesizer
from synthesizers.bayesian_net import BayesianNetBenchmark
from synthesis.structural_generator import StructuralColumnGenerator

from .semantic_router import SemanticRouter


@dataclass
class TableHybridModel:
    table_name: str
    source_df: pd.DataFrame
    original_columns: list[str]
    semantic_roles: dict[str, str]
    structural_columns: list[str]
    modeled_columns: list[str]
    direct_copy: bool
    bayes_model: BayesianNetBenchmark | None

    def sample(self, n_rows: int, random_seed: int = 42) -> pd.DataFrame:
        if self.direct_copy:
            if n_rows == len(self.source_df):
                sampled = self.source_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
            else:
                sampled = self.source_df.sample(n=n_rows, replace=True, random_state=random_seed).reset_index(drop=True)
            return sampled[self.original_columns].copy()

        frames = []
        if self.structural_columns:
            structural = StructuralColumnGenerator(random_seed=random_seed).generate(
                self.source_df,
                self.structural_columns,
                n_rows,
            )
            frames.append(structural)

        if self.modeled_columns and self.bayes_model is not None:
            modeled = self.bayes_model.sample_single_table(n_rows)
            modeled = modeled[self.modeled_columns].copy()
            frames.append(modeled)

        result = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=range(n_rows))
        for column in self.original_columns:
            if column not in result.columns:
                source_series = self.source_df[column]
                result[column] = source_series.sample(n=n_rows, replace=True, random_state=random_seed).reset_index(drop=True)

        return result[self.original_columns].copy()


class GemmaHybridBenchmark(BaseSynthesizer):
    name = "Gemma Hybrid"

    def __init__(self, model_name: str = "gemma4:e4b", cache_path: str | None = None):
        self.router = SemanticRouter(model_name=model_name, cache_path=cache_path)
        self._single_model: TableHybridModel | None = None
        self._table_models: dict[str, TableHybridModel] = {}
        self._table_dtypes: dict[str, dict[str, object]] = {}
        self._relationships: list[dict] = []
        self._children_by_parent: dict[str, list[dict]] = defaultdict(list)
        self._parents_by_child: dict[str, list[dict]] = defaultdict(list)
        self._pk_by_table: dict[str, str] = {}
        self._row_counts: dict[str, int] = {}
        self._child_count_models: dict[tuple[str, str, str, str], dict] = {}
        self._synthetic_tables: dict[str, pd.DataFrame] = {}

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        self._single_model = self._build_table_model("SINGLE_TABLE", data)

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        if self._single_model is None:
            raise RuntimeError("Model not fitted")
        return self._single_model.sample(n_rows)

    @property
    def supports_multi_table(self) -> bool:
        return True

    def fit_multi_table(self, tables: dict[str, pd.DataFrame], metadata: dict, relationships: list[dict]) -> None:
        self._relationships = list(relationships)
        self._children_by_parent.clear()
        self._parents_by_child.clear()
        self._table_models.clear()
        self._table_dtypes.clear()
        self._pk_by_table.clear()
        self._row_counts = {table: len(df) for table, df in tables.items()}
        self._child_count_models.clear()

        for rel in self._relationships:
            self._children_by_parent[rel["parent"]].append(rel)
            self._parents_by_child[rel["child"]].append(rel)
            self._pk_by_table.setdefault(rel["parent"], rel["parent_key"])
            self._pk_by_table.setdefault(rel["child"], rel["child"])

        for table_name, df in tables.items():
            self._pk_by_table.setdefault(table_name, self._infer_primary_key(df))
            self._table_models[table_name] = self._build_table_model(table_name, df)
            self._table_dtypes[table_name] = df.dtypes.to_dict()

        for rel in self._relationships:
            parent = rel["parent"]
            child = rel["child"]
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

            self._child_count_models[(parent, child, rel["parent_key"], child_key)] = {
                "values": values,
                "probs": probs,
            }

    def sample_multi_table(self) -> dict[str, pd.DataFrame]:
        self._synthetic_tables = {}
        for table_name in self._topological_order():
            parent_rels = self._parents_by_child.get(table_name, [])
            if not parent_rels:
                self._synthetic_tables[table_name] = self._sample_root_table(table_name)
            else:
                self._synthetic_tables[table_name] = self._sample_child_table(table_name, parent_rels[0])
        return self._synthetic_tables

    def get_router_stats(self) -> dict[str, int]:
        return dict(self.router.stats)

    def _build_table_model(self, table_name: str, data: pd.DataFrame) -> TableHybridModel:
        semantic_roles = {}
        structural_columns = []
        modeled_columns = []

        direct_copy = len(data) <= 100

        for column in data.columns:
            semantic = self.router.classify_column(table_name, column, data[column], len(data))
            semantic_roles[column] = semantic.role
            if semantic.role in {"identifier", "datetime", "status_code", "reference_lookup"}:
                structural_columns.append(column)
            else:
                modeled_columns.append(column)

        bayes_model = None
        if modeled_columns and not direct_copy:
            bayes_model = BayesianNetBenchmark()
            bayes_model.fit_single_table(data[modeled_columns], {"primary_keys": []})

        return TableHybridModel(
            table_name=table_name,
            source_df=data.copy(),
            original_columns=list(data.columns),
            semantic_roles=semantic_roles,
            structural_columns=structural_columns if not direct_copy else [],
            modeled_columns=modeled_columns if not direct_copy else [],
            direct_copy=direct_copy,
            bayes_model=bayes_model,
        )

    def _sample_root_table(self, table_name: str) -> pd.DataFrame:
        n_rows = self._row_counts[table_name]
        sampled = self._table_models[table_name].sample(n_rows).copy()
        pk = self._pk_by_table[table_name]
        if pk in sampled.columns:
            sampled[pk] = self._make_primary_key_series(sampled[pk], n_rows)
        return self._cast_columns(table_name, sampled)

    def _sample_child_table(self, table_name: str, rel: dict) -> pd.DataFrame:
        parent_df = self._synthetic_tables[rel["parent"]]
        parent_ids = parent_df[rel["parent_key"]].tolist()
        model_key = (rel["parent"], table_name, rel["parent_key"], rel["child_key"])
        count_model = self._child_count_models[model_key]
        child_counts = np.random.choice(
            count_model["values"],
            size=len(parent_ids),
            p=count_model["probs"],
        ).astype(int)
        child_counts = self._align_counts_to_target(child_counts, self._row_counts[table_name])

        fk_values = []
        for parent_id, count in zip(parent_ids, child_counts):
            if count > 0:
                fk_values.extend([parent_id] * int(count))

        target_rows = len(fk_values)
        sampled = self._table_models[table_name].sample(target_rows).copy()
        pk = self._pk_by_table[table_name]
        if pk in sampled.columns:
            sampled[pk] = self._make_primary_key_series(sampled[pk], target_rows)
        sampled[rel["child_key"]] = fk_values[:target_rows]
        return self._cast_columns(table_name, sampled)

    def _make_primary_key_series(self, series: pd.Series, n_rows: int) -> pd.Series:
        non_null = series.dropna()
        if pd.api.types.is_numeric_dtype(series):
            return pd.Series(np.arange(1, n_rows + 1), name=series.name)
        if len(non_null) == 0:
            return pd.Series([f"ID_{idx:06d}" for idx in range(1, n_rows + 1)], name=series.name)

        exemplar = str(non_null.iloc[0])
        if any(char.isdigit() for char in exemplar):
            match = next((value for value in non_null.astype(str) if any(ch.isdigit() for ch in value)), exemplar)
            prefix = "".join(ch for ch in str(match) if not ch.isdigit())
            digits = "".join(ch for ch in str(match) if ch.isdigit())
            width = max(len(digits), 6)
            values = [f"{prefix}{idx:0{width}d}" for idx in range(1, n_rows + 1)]
        else:
            values = [f"{exemplar}_{idx:06d}" for idx in range(1, n_rows + 1)]
        return pd.Series(values, name=series.name)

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
        counts = counts.astype(int, copy=True)
        if len(counts) == 0:
            return counts
        current_total = int(counts.sum())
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

