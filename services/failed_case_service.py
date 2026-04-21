import hashlib
import json
import random
import re
import uuid
from collections import defaultdict, deque

import pandas as pd
from sqlalchemy import create_engine, inspect, text

from config.config import get_data_source, load_config
from ingestion.querylog_miner import QueryLogMiner
from ingestion.sqlglot_parser import DDLParser
from synthesis.masking_engine import MaskingEngine


def _json_safe(value):
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            item = value.item()
            if isinstance(item, float) and pd.isna(item):
                return None
            return item
        except Exception:
            pass
    return str(value)


def _deep_json_safe(value):
    if isinstance(value, dict):
        return {key: _deep_json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_deep_json_safe(item) for item in value]
    return _json_safe(value)


def _is_internal_table(table_name: str) -> bool:
    return str(table_name).startswith("_")


class FailedCaseScenarioService:
    def __init__(self, db_client, config: dict | None = None):
        self.db_client = db_client
        self.config = config or load_config()

    def _get_engine(self, source_name: str):
        source = get_data_source(source_name, self.config)
        return create_engine(source["connection_string"]), source["name"]

    def _get_relationships(self, source_name: str) -> list:
        source = get_data_source(source_name, self.config)
        inspector = inspect(create_engine(source["connection_string"]))
        table_names = {
            t.upper() for t in inspector.get_table_names() if not _is_internal_table(t)
        }

        ddl_dir = self.config.get("ingestion", {}).get("ddl_directory", "datasets/ddl")
        query_dir = self.config.get("ingestion", {}).get("query_log_directory", "datasets/query_logs")
        relationships = DDLParser(ddl_dir).parse_relationships() + QueryLogMiner(query_dir).mine_relationships()
        deduped = {}
        for rel in relationships:
            if rel.source_table.upper() not in table_names or rel.target_table.upper() not in table_names:
                continue
            key = (
                rel.source_table.upper(),
                rel.source_column.upper(),
                rel.target_table.upper(),
                rel.target_column.upper(),
            )
            deduped[key] = rel
        return list(deduped.values())

    def _infer_id_column(self, engine, table_name: str) -> str | None:
        candidates = self._candidate_id_columns(engine, table_name)
        return candidates[0] if candidates else None

    def _candidate_id_columns(self, engine, table_name: str) -> list[str]:
        inspector = inspect(engine)
        candidates: list[str] = []

        try:
            pk = inspector.get_pk_constraint(table_name) or {}
            cols = pk.get("constrained_columns") or []
            if cols:
                candidates.extend(cols)
        except Exception:
            candidates = []

        try:
            columns = [col["name"] for col in inspector.get_columns(table_name)]
        except Exception:
            return candidates

        business_suffixes = ("_NO", "_NUMBER", "_NUM", "_REF")
        for suffix in business_suffixes:
            for column in columns:
                upper = column.upper()
                if upper.endswith(suffix) and column not in candidates:
                    candidates.append(column)

        for token in ("ORDER", "INVC", "ACCT", "SUBSCR", "PLAN"):
            for column in columns:
                upper = column.upper()
                parts = [part for part in upper.split("_") if part]
                if token in upper and column not in candidates and any(
                    part in {"NO", "NUMBER", "REF", "NUM"} for part in parts
                ):
                    candidates.append(column)

        if not candidates:
            for column in columns:
                upper = column.upper()
                if upper.endswith("_ID") and column not in candidates:
                    candidates.append(column)

        if not candidates and columns:
            candidates.append(columns[0])
        return candidates

    def list_traceable_tables(self, source_name: str) -> list[dict]:
        engine, resolved_source = self._get_engine(source_name)
        inspector = inspect(engine)
        options = []
        for table_name in inspector.get_table_names():
            if _is_internal_table(table_name):
                continue
            id_columns = self._candidate_id_columns(engine, table_name)
            if not id_columns:
                continue
            id_column = id_columns[0]
            label = f"{table_name} ({id_column})"
            options.append({
                "table_name": table_name,
                "label": label,
                "id_column": id_column,
                "id_columns": id_columns,
            })
        options.sort(key=lambda item: (0 if "ORD" in item["table_name"].upper() else 1, item["table_name"]))
        return {"source_name": resolved_source, "tables": options}

    def list_id_values(self, source_name: str, table_name: str, id_column: str, search: str | None = None, limit: int = 50) -> dict:
        engine, resolved_source = self._get_engine(source_name)
        sql = f'SELECT DISTINCT "{id_column}" AS value FROM "{table_name}"'
        params = {}
        if search:
            sql += f' WHERE CAST("{id_column}" AS VARCHAR) LIKE :pattern'
            params["pattern"] = f"%{search}%"
        sql += f' ORDER BY CAST("{id_column}" AS VARCHAR) LIMIT {int(limit)}'
        with engine.connect() as conn:
            rows = conn.execute(text(sql), params).fetchall()
        values = [{"value": str(row[0]), "label": str(row[0])} for row in rows if row[0] is not None]
        return {
            "source_name": resolved_source,
            "table_name": table_name,
            "id_column": id_column,
            "values": values,
        }

    def _fetch_rows(self, engine, table_name: str, column_name: str, value, limit: int = 50) -> list[dict]:
        sql = f'SELECT * FROM "{table_name}" WHERE "{column_name}" = :value LIMIT {int(limit)}'
        with engine.connect() as conn:
            rows = conn.execute(text(sql), {"value": value}).fetchall()
        result = []
        for row in rows:
            mapping = dict(row._mapping) if hasattr(row, "_mapping") else dict(row)
            result.append({key: _json_safe(val) for key, val in mapping.items()})
        return result

    def trace_case(self, source_name: str, table_name: str, id_column: str, id_value: str, limit_per_link: int = 25) -> dict:
        engine, resolved_source = self._get_engine(source_name)
        relationships = self._get_relationships(resolved_source)

        root_rows = self._fetch_rows(engine, table_name, id_column, id_value, limit=5)
        if not root_rows:
            raise ValueError(f"No rows found for {table_name}.{id_column} = {id_value}")

        tables = defaultdict(list)
        links = []
        seen_row_keys = set()
        queue = deque([(table_name.upper(), row, "root", 0) for row in root_rows])

        while queue:
            current_table, row, mode, depth = queue.popleft()
            row_key = (
                current_table,
                mode,
                json.dumps(row, sort_keys=True, default=str),
            )
            if row_key in seen_row_keys:
                continue
            seen_row_keys.add(row_key)
            tables[current_table].append(row)

            for rel in relationships:
                source_table = rel.source_table.upper()
                target_table = rel.target_table.upper()
                source_col = rel.source_column
                target_col = rel.target_column

                allow_upstream = mode in {"root", "upstream", "downstream"}
                allow_downstream = mode in {"root", "downstream"}

                if allow_upstream and current_table == source_table:
                    parent_value = row.get(source_col)
                    if parent_value is None:
                        continue
                    related_rows = self._fetch_rows(engine, target_table, target_col, parent_value, limit=limit_per_link)
                    if related_rows:
                        links.append({
                            "from_table": current_table,
                            "to_table": target_table,
                            "via_source_column": source_col,
                            "via_target_column": target_col,
                            "match_value": _json_safe(parent_value),
                            "direction": "upstream",
                            "row_count": len(related_rows),
                        })
                        for related_row in related_rows:
                            next_mode = "upstream" if mode in {"root", "upstream"} else "context"
                            if depth < 3:
                                queue.append((target_table, related_row, next_mode, depth + 1))

                if allow_downstream and current_table == target_table:
                    child_value = row.get(target_col)
                    if child_value is None:
                        continue
                    related_rows = self._fetch_rows(engine, source_table, source_col, child_value, limit=limit_per_link)
                    if related_rows:
                        links.append({
                            "from_table": current_table,
                            "to_table": source_table,
                            "via_source_column": target_col,
                            "via_target_column": source_col,
                            "match_value": _json_safe(child_value),
                            "direction": "downstream",
                            "row_count": len(related_rows),
                        })
                        for related_row in related_rows:
                            if depth < 3:
                                queue.append((source_table, related_row, "downstream", depth + 1))

        payload_tables = []
        for name, rows in sorted(tables.items()):
            unique_rows = []
            seen = set()
            for row in rows:
                encoded = json.dumps(row, sort_keys=True, default=str)
                if encoded in seen:
                    continue
                seen.add(encoded)
                unique_rows.append(row)
            payload_tables.append(
                {
                    "table_name": name,
                    "row_count": len(unique_rows),
                    "rows": unique_rows,
                }
            )

        return {
            "source_name": resolved_source,
            "root": {
                "table_name": table_name.upper(),
                "id_column": id_column,
                "id_value": id_value,
                "rows": root_rows,
            },
            "tables": payload_tables,
            "links": links,
        }

    def _mask_dataframe_consistently(self, df: pd.DataFrame, policies: list, protected_columns: set[str] | None = None) -> pd.DataFrame:
        masking_engine = MaskingEngine(
            self.config.get("generation", {}).get("faker_locale", "en_US")
        )
        result = df.copy()
        protected_columns = protected_columns or set()
        policy_map = {}
        for policy in policies:
            if hasattr(policy, "column_name"):
                policy_map[policy.column_name] = policy
            elif isinstance(policy, dict) and policy.get("column_name"):
                policy_map[policy["column_name"]] = policy

        for column in list(result.columns):
            if column in protected_columns:
                continue
            policy = policy_map.get(column)
            if not policy:
                continue

            strategy = (
                getattr(policy, "masking_strategy", "passthrough")
                if hasattr(policy, "masking_strategy")
                else policy.get("masking_strategy", "passthrough")
            )
            if strategy == "passthrough":
                continue
            if strategy == "suppress":
                result = result.drop(columns=[column])
                continue

            source_series = result[column]
            unique_values = pd.Series(source_series.dropna().unique())
            if unique_values.empty:
                continue

            if strategy == "substitute_realistic":
                masked_uniques = masking_engine._substitute_realistic(unique_values, column, policy)
            elif strategy == "format_preserving":
                masked_uniques = masking_engine._format_preserving(unique_values, column, policy)
            elif strategy == "generalise":
                masked_uniques = masking_engine._generalise(unique_values, column, policy)
            else:
                continue

            mapping = {
                original: _json_safe(masked)
                for original, masked in zip(unique_values.tolist(), masked_uniques.tolist())
            }
            result[column] = source_series.map(lambda value: mapping.get(value) if pd.notna(value) else None)

        return result

    def _looks_identifier(self, column_name: str) -> bool:
        upper = str(column_name).upper()
        return (
            upper.endswith("_ID")
            or upper.endswith("_NO")
            or upper.endswith("_NUM")
            or upper.endswith("_NUMBER")
            or upper.endswith("_REF")
            or "ACCOUNT_NO" in upper
            or "ORDER_NO" in upper
            or "CLAIM_NO" in upper
            or "CARD_LAST4" in upper
        )

    def _looks_sensitive(self, column_name: str) -> bool:
        upper = str(column_name).upper()
        sensitive_tokens = (
            "NAME",
            "EMAIL",
            "PHONE",
            "MSISDN",
            "ADDR",
            "CITY",
            "ZIP",
            "DOB",
            "SSN",
            "MRN",
            "IP",
        )
        return any(token in upper for token in sensitive_tokens)

    def _is_date_like(self, series: pd.Series, column_name: str) -> bool:
        upper = str(column_name).upper()
        if any(token in upper for token in ("DATE", "_DT", "_TS", "TIME", "CREATED_AT")):
            return True
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        non_null = series.dropna()
        if non_null.empty:
            return False
        sample = non_null.iloc[0]
        try:
            parsed = pd.to_datetime(sample)
            return parsed is not pd.NaT
        except Exception:
            return False

    def _stable_int(self, text: str, digits: int = 12) -> int:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return int(digest[:digits], 16)

    def _format_preserve_string(self, value: str, salt: str) -> str:
        chars = []
        for idx, char in enumerate(str(value)):
            seed = self._stable_int(f"{salt}|{idx}|{char}", digits=8)
            if char.isdigit():
                chars.append(str(seed % 10))
            elif char.isalpha():
                alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if char.isupper() else "abcdefghijklmnopqrstuvwxyz"
                chars.append(alphabet[seed % len(alphabet)])
            else:
                chars.append(char)
        result = "".join(chars)
        if result == value:
            # Nudge the final alphanumeric position so the synthetic value visibly differs.
            for pos in range(len(chars) - 1, -1, -1):
                char = chars[pos]
                if char.isdigit():
                    chars[pos] = str((int(char) + 7) % 10)
                    break
                if char.isalpha():
                    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if char.isupper() else "abcdefghijklmnopqrstuvwxyz"
                    chars[pos] = alphabet[(alphabet.index(char) + 5) % len(alphabet)]
                    break
            result = "".join(chars)
        return result

    def _synthesize_identifier_value(self, column_name: str, original_value, salt: str):
        if original_value is None:
            return None
        if isinstance(original_value, bool):
            return original_value
        if isinstance(original_value, (int, float)) and not isinstance(original_value, bool):
            base = self._stable_int(f"{salt}|{original_value}", digits=10)
            return int(base % 900000000) + 100000000
        return self._format_preserve_string(str(original_value), salt)

    def _build_relationship_groups(self, relationships: list, table_names: set[str]) -> dict[str, str]:
        parent: dict[str, str] = {}

        def find(node: str) -> str:
            parent.setdefault(node, node)
            if parent[node] != node:
                parent[node] = find(parent[node])
            return parent[node]

        def union(left: str, right: str) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        for rel in relationships:
            source_table = rel.source_table.upper()
            target_table = rel.target_table.upper()
            if source_table not in table_names or target_table not in table_names:
                continue
            union(
                f"{source_table}.{rel.source_column.upper()}",
                f"{target_table}.{rel.target_column.upper()}",
            )

        return {node: find(node) for node in parent}

    def _build_masking_policies(self, table_name: str, frame: pd.DataFrame, stored_policies: list, protected_columns: set[str]) -> list:
        policy_map = {policy.column_name: policy for policy in stored_policies if hasattr(policy, "column_name")}
        generated = []
        for column in frame.columns:
            if column in protected_columns:
                continue
            existing = policy_map.get(column)
            if existing and getattr(existing, "masking_strategy", "passthrough") != "passthrough":
                generated.append(existing)
                continue
            if self._looks_sensitive(column):
                generated.append(
                    {
                        "column_name": column,
                        "masking_strategy": "substitute_realistic",
                        "pii_classification": "sensitive",
                    }
                )
        return generated

    def _perturb_scalar_value(self, column_name: str, value, scenario_offset_days: int):
        if value is None:
            return None

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            upper = str(column_name).upper()
            factor = 1.0 + ((self._stable_int(f"{column_name}|{value}", digits=6) % 31) - 15) / 100.0
            shifted = float(value) * factor
            if any(token in upper for token in ("RATE", "PCT", "PERCENT")):
                shifted = max(0.0, min(100.0, shifted))
            if isinstance(value, int):
                candidate = int(round(shifted))
                if candidate == value:
                    candidate += 1
                return candidate
            candidate = round(shifted, 2)
            if candidate == value:
                candidate = round(candidate + 1.11, 2)
            return candidate

        try:
            parsed = pd.to_datetime(value)
            if parsed is not pd.NaT:
                shifted = parsed + pd.Timedelta(days=scenario_offset_days)
                if isinstance(value, str):
                    return shifted.strftime("%Y-%m-%d %H:%M:%S") if ":" in value else shifted.strftime("%Y-%m-%d")
                return shifted.to_pydatetime()
        except Exception:
            pass

        return value

    def _json_safe_rows(self, frame: pd.DataFrame) -> list[dict]:
        rows = frame.to_dict(orient="records")
        return [{key: _json_safe(val) for key, val in row.items()} for row in rows]

    def generate_synthetic_case(self, source_name: str, table_name: str, id_column: str, id_value: str) -> dict:
        trace = self.trace_case(source_name, table_name, id_column, id_value)
        engine, _ = self._get_engine(trace["source_name"])
        relationships = self._get_relationships(trace["source_name"])
        table_names = {table_entry["table_name"].upper() for table_entry in trace["tables"]}
        group_map = self._build_relationship_groups(relationships, table_names)

        protected_value_maps: dict[str, dict] = defaultdict(dict)
        scenario_offset_days = 7 + (self._stable_int(f"{trace['source_name']}|{table_name}|{id_value}", digits=4) % 45)

        synthetic_tables = []
        for table_entry in trace["tables"]:
            table_name_entry = table_entry["table_name"]
            rows = table_entry["rows"]
            frame = pd.DataFrame(rows)
            if frame.empty:
                synthetic_tables.append(
                    {
                        "table_name": table_name_entry,
                        "row_count": 0,
                        "columns": [],
                        "rows": [],
                    }
                )
                continue
            with self.db_client.session() as session:
                policies = self.db_client.get_column_policies(
                    session,
                    table_name=table_name_entry,
                    source_name=trace["source_name"],
                )
            synthetic_frame = frame.copy()

            protected_columns: set[str] = set()
            key_candidates = set(self._candidate_id_columns(engine, table_name_entry))

            for column in frame.columns:
                fq_column = f"{table_name_entry.upper()}.{column.upper()}"
                group_key = group_map.get(fq_column)
                if group_key or column in key_candidates or self._looks_identifier(column):
                    protected_columns.add(column)
                    mapping_key = group_key or fq_column
                    value_map = protected_value_maps[mapping_key]
                    synthetic_frame[column] = frame[column].map(
                        lambda value, mk=mapping_key, vm=value_map, col=column: (
                            vm.setdefault(
                                value,
                                self._synthesize_identifier_value(col, value, f"{mk}|{value}")
                            )
                            if pd.notna(value)
                            else None
                        )
                    )

            masking_policies = self._build_masking_policies(
                table_name_entry,
                synthetic_frame,
                policies,
                protected_columns,
            )
            synthetic_frame = self._mask_dataframe_consistently(
                synthetic_frame,
                masking_policies,
                protected_columns=protected_columns,
            )

            for column in synthetic_frame.columns:
                if column in protected_columns:
                    continue
                series = synthetic_frame[column]
                if pd.api.types.is_numeric_dtype(frame[column]) or self._is_date_like(frame[column], column):
                    synthetic_frame[column] = frame[column].map(
                        lambda value, col=column: self._perturb_scalar_value(col, value, scenario_offset_days)
                    )

            synthetic_tables.append(
                {
                    "table_name": table_name_entry,
                    "row_count": len(synthetic_frame),
                    "columns": list(synthetic_frame.columns),
                    "rows": self._json_safe_rows(synthetic_frame),
                }
            )

        scenario_id = str(uuid.uuid4())
        payload = {
            "scenario_id": scenario_id,
            "source_name": trace["source_name"],
            "root": _deep_json_safe(trace["root"]),
            "tables": synthetic_tables,
            "links": _deep_json_safe(trace["links"]),
        }

        with self.db_client.session() as session:
            self.db_client.upsert_failed_case_scenario(
                session,
                {
                    "scenario_id": scenario_id,
                    "source_name": trace["source_name"],
                    "root_table": trace["root"]["table_name"],
                    "id_column": id_column,
                    "id_value": str(id_value),
                    "display_label": f'{trace["root"]["table_name"]}:{id_value}',
                    "trace_payload": _deep_json_safe(trace),
                    "synthetic_payload": _deep_json_safe(payload),
                },
            )

        return payload
