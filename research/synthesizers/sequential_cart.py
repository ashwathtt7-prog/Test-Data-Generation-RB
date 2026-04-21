"""CPU-friendly sequential CART synthesizer for mixed tabular data.

This follows a synthpop-style idea:
1. Generate columns in sequence.
2. Use previously generated columns as predictors.
3. For each target, fit a decision tree and sample values from training rows
   that land in the same leaf.

It supports single-table synthesis directly and multi-table synthesis through
the same explicit relational controller pattern used by the relational
Bayesian benchmark.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from synthesizers.base import BaseSynthesizer


class SequentialCARTBenchmark(BaseSynthesizer):
    name = "Sequential CART"

    def __init__(self, min_samples_leaf: int = 5, max_depth: int | None = 12, random_state: int = 42):
        self._min_samples_leaf = min_samples_leaf
        self._max_depth = max_depth
        self._random_state = random_state
        self._table_columns: list[str] = []
        self._column_types: dict[str, str] = {}
        self._dtypes: dict[str, object] = {}
        self._null_rates: dict[str, float] = {}
        self._target_models: dict[str, dict] = {}
        self._root_distributions: dict[str, dict] = {}

        self._table_models: dict[str, SequentialCARTBenchmark] = {}
        self._relationships: list[dict] = []
        self._children_by_parent: dict[str, list[dict]] = defaultdict(list)
        self._parents_by_child: dict[str, list[dict]] = defaultdict(list)
        self._pk_by_table: dict[str, str] = {}
        self._row_counts: dict[str, int] = {}
        self._child_count_models: dict[tuple[str, str, str, str], dict] = {}
        self._table_columns_by_table: dict[str, list[str]] = {}
        self._table_dtypes_by_table: dict[str, dict[str, object]] = {}

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        self._table_columns = list(data.columns)
        self._column_types = {
            col: "numerical" if pd.api.types.is_numeric_dtype(data[col]) else "categorical"
            for col in data.columns
        }
        self._dtypes = data.dtypes.to_dict()
        self._null_rates = {col: float(data[col].isna().mean()) for col in data.columns}
        self._target_models = {}
        self._root_distributions = {}

        for idx, col in enumerate(self._table_columns):
            series = data[col]
            observed = series.dropna()
            if observed.empty:
                self._root_distributions[col] = {"values": np.array([None], dtype=object), "probs": np.array([1.0])}
                continue

            values, probs = self._empirical_distribution(observed)
            self._root_distributions[col] = {"values": values, "probs": probs}

            if idx == 0:
                continue

            predictors = self._table_columns[:idx]
            train_mask = series.notna()
            if not train_mask.any():
                continue

            X_train = data.loc[train_mask, predictors].copy()
            y_train = data.loc[train_mask, col].copy()

            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            X_encoded = self._encode_features(X_train, encoder)

            if self._column_types[col] == "numerical":
                model = DecisionTreeRegressor(
                    min_samples_leaf=self._min_samples_leaf,
                    max_depth=self._max_depth,
                    random_state=self._random_state,
                )
                y_encoded = pd.to_numeric(y_train, errors="coerce").fillna(0).to_numpy()
            else:
                y_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                y_encoded = y_encoder.fit_transform(y_train.astype(str).to_frame()).ravel()
                model = DecisionTreeClassifier(
                    min_samples_leaf=self._min_samples_leaf,
                    max_depth=self._max_depth,
                    random_state=self._random_state,
                )

            model.fit(X_encoded, y_encoded)
            leaves = model.apply(X_encoded)

            leaf_values: dict[int, np.ndarray] = {}
            leaf_frame = pd.DataFrame({"leaf": leaves, "value": y_train.to_numpy(object)})
            for leaf_id, group in leaf_frame.groupby("leaf"):
                leaf_values[int(leaf_id)] = group["value"].to_numpy(object)

            self._target_models[col] = {
                "predictors": predictors,
                "feature_encoder": encoder,
                "model": model,
                "leaf_values": leaf_values,
                "fallback": self._root_distributions[col],
            }

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        synthetic = pd.DataFrame(index=np.arange(n_rows))

        for idx, col in enumerate(self._table_columns):
            if idx == 0 or col not in self._target_models:
                synthetic[col] = self._sample_empirical(self._root_distributions[col], n_rows)
            else:
                model_info = self._target_models[col]
                X = synthetic[model_info["predictors"]].copy()
                X_encoded = self._encode_features(X, model_info["feature_encoder"])
                leaves = model_info["model"].apply(X_encoded)

                generated = np.empty(n_rows, dtype=object)
                for leaf_id in np.unique(leaves):
                    idxs = np.where(leaves == leaf_id)[0]
                    candidates = model_info["leaf_values"].get(int(leaf_id))
                    if candidates is None or len(candidates) == 0:
                        candidates = model_info["fallback"]["values"]
                    generated[idxs] = np.random.choice(candidates, size=len(idxs), replace=True)

                synthetic[col] = generated

            synthetic[col] = self._apply_null_rate(synthetic[col], self._null_rates[col])
            synthetic[col] = self._cast_series(col, synthetic[col])

        return synthetic[self._table_columns]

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

        for rel in self._relationships:
            self._children_by_parent[rel["parent"]].append(rel)
            self._parents_by_child[rel["child"]].append(rel)
            self._pk_by_table.setdefault(rel["parent"], rel["parent_key"])
            self._pk_by_table.setdefault(rel["child"], rel["child_key"].replace("_ID", "_ID"))

        for table_name, df in tables.items():
            self._table_columns_by_table[table_name] = list(df.columns)
            self._table_dtypes_by_table[table_name] = df.dtypes.to_dict()
            self._pk_by_table[table_name] = self._pk_by_table.get(table_name) or self._infer_primary_key(df)

            model = SequentialCARTBenchmark(
                min_samples_leaf=self._min_samples_leaf,
                max_depth=self._max_depth,
                random_state=self._random_state,
            )
            model.fit_single_table(df, {"primary_keys": [self._pk_by_table[table_name]]})
            self._table_models[table_name] = model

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
                child_counts = np.random.choice(
                    count_model["values"],
                    size=len(parent_ids),
                    p=count_model["probs"],
                ).astype(int)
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

    def _encode_features(self, X: pd.DataFrame, encoder: OrdinalEncoder) -> np.ndarray:
        X = X.copy()
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(-1)
            else:
                X[col] = X[col].astype(str).fillna("<NA>")
        if not hasattr(encoder, "categories_"):
            return encoder.fit_transform(X)
        return encoder.transform(X)

    def _empirical_distribution(self, observed: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        counts = observed.value_counts(normalize=True, dropna=True)
        return counts.index.to_numpy(object), counts.values.astype(float)

    def _sample_empirical(self, dist: dict, n_rows: int) -> np.ndarray:
        return np.random.choice(dist["values"], size=n_rows, p=dist["probs"], replace=True)

    def _apply_null_rate(self, series: pd.Series, null_rate: float) -> pd.Series:
        result = pd.Series(series, copy=True)
        if null_rate > 0:
            null_mask = np.random.random(len(result)) < null_rate
            result.loc[null_mask] = None
        return result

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
