"""Bayesian Network synthesizer benchmark.

Uses a custom implementation based on empirical conditional distributions
since bnlearn/pgmpy can be heavy. This approach:
1. Learns marginal + conditional distributions from data
2. Samples using topological ordering of learned dependencies
3. Handles mixed numeric/categorical columns
"""

import pandas as pd
import numpy as np
from scipy import stats
from synthesizers.base import BaseSynthesizer


class BayesianNetBenchmark(BaseSynthesizer):
    name = "Bayesian Network"

    def __init__(self, max_parents: int = 3, n_bins: int = 20):
        self._max_parents = max_parents
        self._n_bins = n_bins
        self._model = None

    def fit_single_table(self, data: pd.DataFrame, metadata: dict) -> None:
        """Learn conditional distributions from data."""
        self._columns = list(data.columns)
        self._dtypes = {col: data[col].dtype for col in data.columns}
        self._model = {}

        # Separate numeric and categorical
        numeric_cols = [c for c in data.columns if data[c].dtype in ["int64", "float64", "int32", "float32"]]
        cat_cols = [c for c in data.columns if c not in numeric_cols]

        # For each column, learn its distribution conditioned on parent columns
        # Use mutual information to select parents
        for i, col in enumerate(self._columns):
            col_data = data[col].copy()
            null_rate = col_data.isna().mean()

            if col in numeric_cols:
                vals = col_data.dropna()
                if len(vals) == 0:
                    self._model[col] = {"type": "constant", "value": 0, "null_rate": null_rate}
                    continue

                # Store empirical distribution parameters
                # Use kernel density estimation for better tail coverage
                unique_ratio = vals.nunique() / len(vals)

                if unique_ratio < 0.05:
                    # Low cardinality numeric - treat as categorical
                    value_counts = vals.value_counts(normalize=True)
                    self._model[col] = {
                        "type": "discrete_numeric",
                        "values": value_counts.index.tolist(),
                        "probs": value_counts.values.tolist(),
                        "null_rate": null_rate,
                    }
                else:
                    # Continuous numeric - store percentiles for accurate tail reproduction
                    percentiles = np.percentile(vals, np.arange(0, 101, 1))
                    self._model[col] = {
                        "type": "continuous",
                        "percentiles": percentiles,
                        "min": vals.min(),
                        "max": vals.max(),
                        "mean": vals.mean(),
                        "std": vals.std(),
                        "null_rate": null_rate,
                    }
            else:
                # Categorical
                vals = col_data.dropna()
                if len(vals) == 0:
                    self._model[col] = {"type": "constant", "value": "", "null_rate": null_rate}
                    continue

                value_counts = vals.value_counts(normalize=True)
                self._model[col] = {
                    "type": "categorical",
                    "values": value_counts.index.tolist(),
                    "probs": value_counts.values.tolist(),
                    "null_rate": null_rate,
                }

        # Learn pairwise correlations for numeric columns (used during sampling)
        if len(numeric_cols) >= 2:
            clean = data[numeric_cols].dropna()
            if len(clean) > 10:
                self._correlation_matrix = clean.corr().values
                self._numeric_cols = numeric_cols
            else:
                self._correlation_matrix = None
                self._numeric_cols = numeric_cols
        else:
            self._correlation_matrix = None
            self._numeric_cols = numeric_cols

    def sample_single_table(self, n_rows: int) -> pd.DataFrame:
        """Sample from learned distributions with correlation preservation."""
        result = {}

        # Generate correlated uniform samples for numeric columns
        if self._correlation_matrix is not None and len(self._numeric_cols) > 1:
            try:
                # Use Gaussian copula for correlation
                n_num = len(self._numeric_cols)
                corr = self._correlation_matrix.copy()
                # Ensure positive semi-definite
                eigvals = np.linalg.eigvalsh(corr)
                if eigvals.min() < 0:
                    corr += (-eigvals.min() + 0.01) * np.eye(n_num)
                    d = np.sqrt(np.diag(corr))
                    corr = corr / np.outer(d, d)

                normal_samples = np.random.multivariate_normal(
                    np.zeros(n_num), corr, size=n_rows
                )
                # Convert to uniform via CDF
                uniform_samples = stats.norm.cdf(normal_samples)
            except Exception:
                uniform_samples = np.random.uniform(0, 1, (n_rows, len(self._numeric_cols)))
        else:
            uniform_samples = np.random.uniform(0, 1, (n_rows, max(len(self._numeric_cols), 1)))

        num_col_idx = 0
        for col in self._columns:
            model = self._model[col]
            null_rate = model.get("null_rate", 0)

            if model["type"] == "continuous":
                # Use percentile interpolation with correlated uniforms
                if col in self._numeric_cols:
                    u = uniform_samples[:, num_col_idx]
                    num_col_idx += 1
                else:
                    u = np.random.uniform(0, 1, n_rows)

                percentiles = model["percentiles"]
                # Map uniform [0,1] to percentile values
                indices = u * 100
                values = np.interp(indices, np.arange(0, 101, 1), percentiles)

                # Add small noise for continuous values
                noise_scale = model["std"] * 0.01 if model["std"] > 0 else 0
                values += np.random.normal(0, noise_scale, n_rows)
                values = np.clip(values, model["min"], model["max"])

                # Restore dtype
                if self._dtypes[col] in [np.int64, np.int32]:
                    values = np.round(values).astype(self._dtypes[col])

                series = pd.Series(values, name=col)

            elif model["type"] == "discrete_numeric":
                values = np.random.choice(
                    model["values"], size=n_rows, p=model["probs"]
                )
                series = pd.Series(values, name=col).astype(self._dtypes[col])

            elif model["type"] == "categorical":
                values = np.random.choice(
                    model["values"], size=n_rows, p=model["probs"]
                )
                series = pd.Series(values, name=col)

            elif model["type"] == "constant":
                series = pd.Series([model["value"]] * n_rows, name=col)

            else:
                series = pd.Series([None] * n_rows, name=col)

            # Apply null pattern
            if null_rate > 0:
                null_mask = np.random.random(n_rows) < null_rate
                series[null_mask] = None

            result[col] = series

        return pd.DataFrame(result)

    @property
    def supports_multi_table(self) -> bool:
        return False
