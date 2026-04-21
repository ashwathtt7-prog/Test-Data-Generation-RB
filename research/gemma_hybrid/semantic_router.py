from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, asdict

import pandas as pd

from .ollama_client import OllamaClient


VALID_ROLES = {
    "identifier",
    "datetime",
    "status_code",
    "reference_lookup",
    "categorical",
    "numeric_measure",
    "free_text",
    "pii_text",
}


@dataclass
class ColumnSemantic:
    role: str
    decided_by: str
    reasoning: str


class SemanticRouter:
    def __init__(self, model_name: str = "gemma4:e4b", cache_path: str | None = None):
        self.client = OllamaClient(model_name=model_name)
        self.cache_path = cache_path
        self.cache = self._load_cache()
        self.stats = {
            "gemma_calls": 0,
            "cache_hits": 0,
            "heuristic_hits": 0,
        }

    def classify_column(self, table_name: str, column_name: str, series: pd.Series, row_count: int) -> ColumnSemantic:
        heuristic = self._heuristic_classify(column_name, series, row_count)
        if heuristic is not None:
            self.stats["heuristic_hits"] += 1
            return heuristic

        cache_key = self._fingerprint(table_name, column_name, series)
        cached = self.cache.get(cache_key)
        if cached:
            self.stats["cache_hits"] += 1
            return ColumnSemantic(**cached)

        prompt = self._build_prompt(table_name, column_name, series, row_count)
        response = self.client.generate(prompt)
        semantic = self._parse_response(response)
        self.cache[cache_key] = asdict(semantic)
        self._save_cache()
        self.stats["gemma_calls"] += 1
        return semantic

    def _heuristic_classify(self, column_name: str, series: pd.Series, row_count: int) -> ColumnSemantic | None:
        upper = column_name.upper()
        non_null = series.dropna()
        unique_count = int(non_null.nunique()) if len(non_null) else 0
        unique_ratio = unique_count / max(len(non_null), 1) if len(non_null) else 0.0

        if upper.endswith("_ID") or "UUID" in upper or "KEY" in upper:
            return ColumnSemantic("identifier", "heuristic", "Identifier naming pattern")

        if any(token in upper for token in ("DATE", "_DT", "_TS", "TIME")):
            return ColumnSemantic("datetime", "heuristic", "Datetime naming pattern")

        if any(token in upper for token in ("_STAT", "_FLG", "_CD", "_TYPE")):
            return ColumnSemantic("status_code", "heuristic", "Status/code naming pattern")

        if row_count <= 100 and unique_count <= max(20, int(row_count * 0.8)):
            return ColumnSemantic("reference_lookup", "heuristic", "Small lookup-like table column")

        if pd.api.types.is_numeric_dtype(series) and unique_ratio < 0.95:
            return ColumnSemantic("numeric_measure", "heuristic", "Numeric non-identifier column")

        if unique_count <= max(12, int(row_count * 0.02)):
            return ColumnSemantic("categorical", "heuristic", "Low-cardinality column")

        return None

    def _build_prompt(self, table_name: str, column_name: str, series: pd.Series, row_count: int) -> str:
        non_null = series.dropna()
        value_counts = non_null.astype(str).value_counts().head(8)
        top_values = [{k: int(v)} for k, v in value_counts.items()]
        samples = non_null.astype(str).head(8).tolist()
        dtype_name = str(series.dtype)
        null_rate = round(float(series.isna().mean()), 4)
        unique_count = int(non_null.nunique()) if len(non_null) else 0

        return f"""
You are classifying one enterprise database column for synthetic data generation.
Return JSON only, no markdown.

Allowed roles:
- identifier
- datetime
- status_code
- reference_lookup
- categorical
- numeric_measure
- free_text
- pii_text

Table: {table_name}
Column: {column_name}
dtype: {dtype_name}
row_count: {row_count}
null_rate: {null_rate}
unique_non_null_values: {unique_count}
sample_values: {json.dumps(samples, ensure_ascii=True)}
top_values: {json.dumps(top_values, ensure_ascii=True)}

Rules:
- identifier: primary-key-like, foreign-key-like, account/order/invoice id, mostly unique code
- datetime: date/timestamp/time field
- status_code: finite operational codes, statuses, flags, enums
- reference_lookup: lookup/plan/category/reference values, especially in small tables
- categorical: non-free-text business category or repeated text label
- numeric_measure: amount/count/usage/duration/rate/score/continuous metric
- free_text: open-ended text, names, addresses, descriptions, comments
- pii_text: person-identifying text like full name, email, phone, address

Respond with JSON object:
{{
  "role": "<one allowed role>",
  "reasoning": "<short reason under 20 words>"
}}
""".strip()

    def _parse_response(self, response: str) -> ColumnSemantic:
        match = re.search(r"\{.*\}", response, re.DOTALL)
        payload = match.group(0) if match else response
        try:
            parsed = json.loads(payload)
            role = str(parsed.get("role", "")).strip().lower()
            reasoning = str(parsed.get("reasoning", "")).strip() or "Gemma classification"
            if role not in VALID_ROLES:
                role = "free_text"
            return ColumnSemantic(role=role, decided_by="gemma", reasoning=reasoning)
        except Exception:
            return ColumnSemantic(role="free_text", decided_by="gemma", reasoning="Fallback due to parse error")

    def _fingerprint(self, table_name: str, column_name: str, series: pd.Series) -> str:
        non_null = series.dropna().astype(str)
        payload = {
            "table": table_name,
            "column": column_name,
            "dtype": str(series.dtype),
            "null_rate": round(float(series.isna().mean()), 4),
            "unique": int(non_null.nunique()) if len(non_null) else 0,
            "samples": non_null.head(6).tolist(),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict:
        if not self.cache_path or not os.path.exists(self.cache_path):
            return {}
        try:
            with open(self.cache_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as handle:
            json.dump(self.cache, handle, indent=2)

