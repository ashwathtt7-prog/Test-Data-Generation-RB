"""
Relational Bayesian Pipeline Orchestrator
"""

from __future__ import annotations

import os
import sys
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

for env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(env_var, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = REPO_ROOT / "research"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RESEARCH_DIR) not in sys.path:
    sys.path.append(str(RESEARCH_DIR))

from config.config import get_data_source
from db.client import DatabaseClient
import db.schema as db_models
from delivery.packager import DeliveryPackager
from graph.knowledge_graph import get_knowledge_graph
from ingestion.querylog_miner import QueryLogMiner
from ingestion.schema_connector import SchemaConnector
from ingestion.sqlglot_parser import DDLParser
from models.schemas import ColumnPolicySchema, GenerationStrategySchema
from pipeline.orchestrator import (
    PHASE_GENERATION,
    PHASE_PLANNING,
    PHASE_REASONING,
    PHASE_SCHEMA,
    PHASE_VALIDATION,
    PipelineOrchestrator as LegacyPipelineOrchestrator,
)
from synthesis.data_validator import DataValidator
from synthesis.dedup_registry import DedupEngine
from synthesis.edge_case_engine import EdgeCaseEngine
from synthesis.masking_engine import MaskingEngine
from synthesis.production_defect_detector import ProductionDefectDetector, reports_to_api_payload
from synthesis.table_profile import build_generation_profile
from synthesizers.relational_bayesian import RelationalBayesianBenchmark

logger = logging.getLogger(__name__)


class RelationalBayesianPipelineOrchestrator(LegacyPipelineOrchestrator):
    """Experimental pipeline that replaces LLM-driven generation with a local relational Bayesian stack."""

    def __init__(self):
        super().__init__()
        self.db_client = DatabaseClient()
        self.db_client.initialize()

    def execute_pipeline(
        self,
        run_id: str,
        table_filter: list[str] | None = None,
        fast_mode: bool = False,
        source_name: str | None = None,
    ):
        self.run_id = run_id
        try:
            with self.db_client.session() as session:
                run = session.query(db_models.PipelineRun).filter_by(run_id=run_id).first()
                resolved_source_name = source_name or (run.source_name if run else None)

            self.source_config = get_data_source(resolved_source_name, self.config)
            self.source_name = self.source_config["name"]

            self._update_status("Analyze Schema", 2.0)
            self._log_phase_event(
                PHASE_SCHEMA,
                "schema_ingestion",
                "Connecting to the selected source database and reading schema metadata.",
                status="running",
            )

            connector = SchemaConnector(self.source_config["connection_string"])
            tables = connector.extract_schema()

            ddl_parser = DDLParser(self.config["ingestion"]["ddl_directory"])
            explicit_rels = ddl_parser.parse_relationships()
            miner = QueryLogMiner(self.config["ingestion"]["query_log_directory"])
            implicit_rels = miner.mine_relationships()
            all_rels = explicit_rels + implicit_rels

            if table_filter:
                filter_set = {name.upper() for name in table_filter}
                tables = [table for table in tables if table.table_name.upper() in filter_set]
                all_rels = [
                    rel for rel in all_rels
                    if rel.source_table.upper() in filter_set and rel.target_table.upper() in filter_set
                ]

            self._log_phase_event(
                PHASE_SCHEMA,
                "schema_ingestion",
                f"Schema extraction finished with {len(tables)} tables and {len(all_rels)} relationships.",
                status="completed",
                details={"tables": len(tables), "relationships": len(all_rels)},
            )

            kg = get_knowledge_graph()
            kg.build_graph(tables, all_rels)
            self._log_phase_event(
                PHASE_SCHEMA,
                "knowledge_graph_build",
                "Built the in-memory dependency graph used by the relational controller.",
                status="completed",
                details={"tables": len(tables), "relationships": len(all_rels)},
            )

            domain_map = kg.partition_domains()
            if not domain_map:
                domain_map = {table.table_name: self._infer_domain_name(table.table_name) for table in tables}
            for table_name, domain in domain_map.items():
                kg.set_domain(table_name, domain)
            self._log_phase_event(
                PHASE_SCHEMA,
                "domain_partitioning",
                f"Assigned {len(set(domain_map.values()))} business domain groups for planning and reporting.",
                status="completed",
                details={"domains": sorted(set(domain_map.values()))},
            )

            domains_list = sorted(set(domain_map.values()))
            self._upsert_table_metadata_records(tables, domain_map)
            with self.db_client.session() as session:
                self.db_client.create_run_log(session, self.run_id, domains_list, source_name=self.source_name)

            self._update_status("Profile Columns", 20.0)
            for table in tables:
                self._profile_table_semantics(table, domain_map, kg, all_rels)

            self._run_generation_and_validation(
                connector=connector,
                tables=tables,
                all_rels=all_rels,
                domain_map=domain_map,
                domains_list=domains_list,
                table_filter=table_filter,
            )

        except Exception as exc:
            logger.error("Relational Bayesian pipeline execution failed: %s", exc, exc_info=True)
            self._update_status("Failed", 100.0, "failed")
            with self.db_client.session() as session:
                self.db_client.update_run_log(
                    session,
                    self.run_id,
                    status="failed",
                    completed_at=datetime.utcnow(),
                )
            self._log_phase_event(
                PHASE_VALIDATION,
                "delivery",
                "The relational Bayesian pipeline failed before delivery completed.",
                status="failed",
                details={"error": str(exc)[:500]},
            )

    def _profile_table_semantics(self, table, domain_map, kg, all_rels):
        table_name = table.table_name
        domain = domain_map.get(table_name, "unknown")
        cached_policies = self._load_existing_policies(table_name)
        if cached_policies:
            table_policies = [cached_policies[col.column_name] for col in table.columns if col.column_name in cached_policies]
            self._log_phase_event(
                PHASE_REASONING,
                "policy_cache_hit",
                f"Reused cached semantic policies for {table_name}.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight="This run is using previously approved local heuristic policies; no external model call was required.",
                details={"columns": len(table_policies)},
            )
        else:
            table_policies = []
            for column in table.columns:
                policy = self._build_heuristic_policy(table, column, domain)
                self._save_column_policy(policy, pii_source="heuristic")
                kg.update_column_policy(table_name, column.column_name, policy.model_dump())
                table_policies.append(policy)
                self._log_phase_event(
                    PHASE_REASONING,
                    "semantic_policy",
                    f"Profiled {table_name}.{column.column_name} with local semantic heuristics.",
                    table_name=table_name,
                    domain=domain,
                    status="completed",
                    llm_insight=(policy.notes or policy.sensitivity_reason or "")[:280],
                    details={
                        "column": column.column_name,
                        "pii": policy.pii_classification,
                        "masking": policy.masking_strategy,
                        "dedup_mode": policy.dedup_mode,
                        "importance": policy.business_importance,
                    },
                )
        self.column_policies_cache[table_name] = table_policies

        strategy_record = self._load_existing_strategy(table_name)
        if strategy_record:
            strategy = GenerationStrategySchema(
                table_name=strategy_record.table_name,
                domain=strategy_record.domain or domain,
                tier_override=strategy_record.tier_override,
                temporal_constraints=strategy_record.temporal_constraints or [],
                post_generation_rules=strategy_record.post_generation_rules or [],
                edge_case_injection_pct=strategy_record.edge_case_injection_pct or self.config["generation"].get("edge_case_default_pct", 0.05),
                notes=strategy_record.notes or "",
            )
            self._log_phase_event(
                PHASE_PLANNING,
                "strategy_cache_hit",
                f"Reused cached relational generation strategy for {table_name}.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={"tier_override": strategy.tier_override},
            )
        else:
            strategy = self._build_relational_strategy(table, domain, table_policies, all_rels)
            self._save_generation_strategy(strategy)
            self._log_phase_event(
                PHASE_PLANNING,
                "relational_strategy",
                f"Built the relational Bayesian plan for {table_name}.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={
                    "temporal_constraints": len(strategy.temporal_constraints),
                    "post_generation_rules": len(strategy.post_generation_rules),
                    "edge_case_injection_pct": strategy.edge_case_injection_pct,
                },
            )
        self.strategies_cache[table_name] = strategy

    def _run_generation_and_validation(self, connector, tables, all_rels, domain_map, domains_list, table_filter):
        self._update_status("Generate Relational Bayesian Data", 60.0)
        masking_engine = MaskingEngine(self.config["generation"].get("faker_locale", "en_US"))
        edge_case_engine = EdgeCaseEngine()
        dedup_engine = DedupEngine(self.db_client)

        sorted_tables = self._topological_sort(tables, all_rels)
        source_frames: dict[str, pd.DataFrame] = {}
        masked_frames: dict[str, pd.DataFrame] = {}
        rb_input_frames: dict[str, pd.DataFrame] = {}

        for table in sorted_tables:
            table_name = table.table_name
            domain = domain_map.get(table_name, "unknown")
            source_df = pd.read_sql(f'SELECT * FROM "{table_name}"', connector.engine)
            source_frames[table_name] = source_df
            masked_df = masking_engine.mask_dataframe(source_df, self.column_policies_cache[table_name])
            masked_frames[table_name] = masked_df
            profile = build_generation_profile(table_name, source_df, masked_df, self.column_policies_cache[table_name], all_rels)
            self.table_profiles_cache[table_name] = profile
            self._log_phase_event(
                PHASE_PLANNING,
                "table_profile",
                f"Profiled {table_name}: {len(profile.structural_columns)} structural, {len(profile.modeled_columns)} modeled, {len(profile.sensitive_columns)} sensitive columns.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(self.strategies_cache[table_name]),
                details={
                    "fingerprint": profile.fingerprint,
                    "structural_columns": len(profile.structural_columns),
                    "modeled_columns": len(profile.modeled_columns),
                    "sensitive_columns": len(profile.sensitive_columns),
                },
            )
            rb_input_frames[table_name] = self._prepare_relational_bayesian_frame(source_df, masked_df, profile)

        rb_relationships = self._convert_relationships_for_rb(sorted_tables, all_rels, rb_input_frames)
        rb_generator = RelationalBayesianBenchmark()
        self._log_phase_event(
            PHASE_GENERATION,
            "relational_bayesian_fit",
            "Training the relational Bayesian models and learning parent-child count distributions.",
            status="running",
            llm_insight="The local controller is fitting one Bayesian table model per table and learning child-per-parent counts directly from the source data.",
            details={"tables": list(rb_input_frames.keys()), "relationships": len(rb_relationships)},
        )
        rb_generator.fit_multi_table(rb_input_frames, {}, rb_relationships)
        synthetic_tables = rb_generator.sample_multi_table()
        self._log_phase_event(
            PHASE_GENERATION,
            "relational_bayesian_fit",
            "Relational Bayesian model training completed.",
            status="completed",
            llm_insight="Bayesian marginals, correlations, and FK count models are now ready for row synthesis.",
            details={"tables": list(rb_input_frames.keys()), "relationships": len(rb_relationships)},
        )

        for index, table in enumerate(sorted_tables):
            table_name = table.table_name
            domain = domain_map.get(table_name, "unknown")
            progress = 68.0 + (index / max(len(sorted_tables), 1) * 20.0)
            self._update_status(f"Generating {table_name}", progress)
            strategy = self.strategies_cache[table_name]
            source_df = source_frames[table_name]

            synthetic_df = synthetic_tables.get(table_name)
            if synthetic_df is None:
                synthetic_df = masked_frames[table_name].sample(n=len(source_df), replace=True, random_state=42).reset_index(drop=True)

            synthetic_df = self._restore_output_columns(table_name, source_df, masked_frames[table_name], synthetic_df)
            self._log_phase_event(
                PHASE_GENERATION,
                "relational_generation",
                f"Generated baseline synthetic rows for {table_name} using the relational Bayesian engine.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={"row_count": len(synthetic_df), "columns": len(synthetic_df.columns), "method": "relational_bayesian"},
            )

            synthetic_df = self._apply_shared_repairs(
                table_name=table_name,
                synthetic_df=synthetic_df,
                source_df=source_df,
                policies=self.column_policies_cache[table_name],
                relationships=all_rels,
                strategy=strategy,
            )
            self._log_phase_event(
                PHASE_GENERATION,
                "constraint_repairs",
                f"Applied FK stitching, allowed-value enforcement, temporal repairs, and uniqueness fixes for {table_name}.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={"relationships_considered": len(all_rels)},
            )

            self._update_boundary_keys(table_name, domain, synthetic_df, all_rels)
            injection_pct = strategy.edge_case_injection_pct or self.config["generation"].get("edge_case_default_pct", 0.05)
            synthetic_df = edge_case_engine.inject_edge_cases(table_name, synthetic_df, self.column_policies_cache[table_name], injection_pct)
            self._log_phase_event(
                PHASE_GENERATION,
                "edge_case_injection",
                f"Replayed and injected edge cases into {table_name} at {round(injection_pct * 100, 1)}%.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight="Rare tails are preserved statistically and reinforced with explicit edge-case replay after generation.",
                details={"edge_case_injection_pct": injection_pct},
            )

            dominant_dedup = self._get_dominant_dedup_mode(self.column_policies_cache[table_name])
            fk_cols = [rel.source_column for rel in all_rels if rel.source_table.upper() == table_name.upper()]
            synthetic_df = dedup_engine.deduplicate(table_name, synthetic_df, dominant_dedup, fk_cols, self.run_id)
            self._log_phase_event(
                PHASE_GENERATION,
                "deduplication",
                f"Deduplicated {table_name} using {dominant_dedup} mode.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight="Entity tables are kept unique, while reference and event tables keep realistic repetition patterns.",
                details={"dedup_mode": dominant_dedup},
            )

            self.generated_data[table_name] = self._coerce_output_dtypes(source_df, synthetic_df)
            self.generated_tiers[table_name] = "hybrid"
            self._append_completed_table(table_name)
            self._log_phase_event(
                PHASE_GENERATION,
                "generation_complete",
                f"Generated {len(self.generated_data[table_name])} synthetic rows for {table_name}.",
                table_name=table_name,
                domain=domain,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={"tier": "hybrid", "rows_generated": len(self.generated_data[table_name]), "columns": len(self.generated_data[table_name].columns)},
            )

        self._validate_and_package(connector, all_rels, masking_engine, source_frames, domains_list, table_filter)

    def _validate_and_package(self, connector, all_rels, masking_engine, source_frames, domains_list, table_filter):
        self._update_status("Validate And Package", 90.0)
        validation_cfg = self.config.get("validation", {})
        all_validation_results = {}

        for table_name, synthetic_df in self.generated_data.items():
            strategy = self.strategies_cache[table_name]
            policies = self.column_policies_cache[table_name]
            validator = DataValidator(table_name)
            real_df = source_frames[table_name]
            real_masked = masking_engine.mask_dataframe(real_df, policies)

            results = []
            results.extend(
                validator.validate_statistical_fidelity(
                    real_masked,
                    synthetic_df,
                    policies,
                    ks_alpha=validation_cfg.get("ks_test_alpha", 0.05),
                    jsd_threshold=validation_cfg.get("jsd_threshold", 0.15),
                )
            )
            results.extend(
                validator.validate_pii_leakage(
                    synthetic_df,
                    real_df,
                    policies,
                    presidio_scanner=None,
                    reid_threshold=validation_cfg.get("reid_risk_threshold", 0.85),
                )
            )
            table_rels = [rel for rel in all_rels if rel.source_table.upper() == table_name.upper()]
            results.extend(validator.validate_lineage_integrity(synthetic_df, table_rels, self.generated_data, strategy))
            results.extend(validator.validate_business_rules(synthetic_df, strategy.post_generation_rules, policies))
            all_validation_results[table_name] = results

            failures = [result for result in results if not result.passed]
            self._log_phase_event(
                PHASE_VALIDATION,
                "validation",
                f"Validated {table_name}: {len(results) - len(failures)}/{len(results)} checks passed.",
                table_name=table_name,
                status="completed",
                llm_insight=self._build_strategy_insight(strategy),
                details={"total_checks": len(results), "failed": len(failures), "failures": [failure.check_name for failure in failures][:10]},
            )

        packager = DeliveryPackager(self.config)
        edge_case_coverage = {
            table_name: float(df["_edge_case"].mean()) if "_edge_case" in df.columns else 0.0
            for table_name, df in self.generated_data.items()
        }
        generation_strategies = {table_name: self.generated_tiers.get(table_name, "hybrid") for table_name in self.generated_data}
        manifest = packager.package(
            run_id=self.run_id,
            source_name=self.source_name,
            synthetic_datasets=self.generated_data,
            validation_results=all_validation_results,
            generation_strategies=generation_strategies,
            edge_case_coverage=edge_case_coverage,
            domains=domains_list,
        )
        self._run_production_defect_scan(connector, all_rels, table_filter, manifest)

        with self.db_client.session() as session:
            self.db_client.update_run_log(
                session,
                self.run_id,
                status="completed",
                domains_completed=domains_list,
                domains_pending=[],
                tables_completed=list(self.generated_data.keys()),
                validation_results={table_name: [result.model_dump() for result in results] for table_name, results in all_validation_results.items()},
                completed_at=datetime.utcnow(),
            )

        self._log_phase_event(
            PHASE_VALIDATION,
            "delivery",
            "Packaged the synthetic outputs and wrote the delivery manifest.",
            status="completed",
            llm_insight="Delivery artifacts now contain relational-Bayesian-generated data plus validation evidence for review.",
            details={"output_path": str(manifest.output_path), "tables_delivered": list(self.generated_data.keys())},
        )
        self._update_status("Completed", 100.0, "completed")

    def _upsert_table_metadata_records(self, tables, domain_map: dict[str, str]) -> None:
        with self.db_client.session() as session:
            for table in tables:
                existing = session.query(db_models.TableMetadataRecord).filter_by(
                    source_name=self.source_name,
                    table_name=table.table_name,
                ).first()
                payload = {
                    "source_name": self.source_name,
                    "table_name": table.table_name,
                    "row_count": int(table.row_count or 0),
                    "column_count": int(table.column_count or 0),
                    "domain": domain_map.get(table.table_name, "unknown"),
                }
                if existing:
                    for key, value in payload.items():
                        setattr(existing, key, value)
                else:
                    session.add(db_models.TableMetadataRecord(**payload))

    def _build_heuristic_policy(self, table, column, domain: str) -> ColumnPolicySchema:
        column_name = column.column_name
        upper = column_name.upper()
        top_values = [entry.get("value") for entry in (column.top_values or []) if entry.get("value") is not None]
        row_count = max(int(table.row_count or 0), 1)
        unique_ratio = float(column.unique_count or 0) / row_count

        pii_classification = "none"
        masking_strategy = "passthrough"
        sensitivity_reason = "No sensitive pattern detected from column name and sampled statistics."
        if any(token in upper for token in ("EMAIL", "PHONE", "MSISDN", "SSN", "ADDR", "NAME", "CITY", "ZIP")):
            pii_classification = "sensitive_business"
            sensitivity_reason = "Sensitive customer or contact attribute detected from the column name."
            masking_strategy = "format_preserving" if any(token in upper for token in ("SSN", "MSISDN", "PHONE")) else "substitute_realistic"

        constraint_profile = {}
        if column.min_value is not None:
            constraint_profile["min"] = column.min_value
        if column.max_value is not None:
            constraint_profile["max"] = column.max_value
        if top_values and (column.unique_count or 0) <= 30:
            constraint_profile["allowed_values"] = top_values

        if upper.endswith("_ID") or "UUID" in upper or "KEY" in upper:
            business_importance = "low"
        elif any(token in upper for token in ("AMT", "BAL", "RATE", "QTY", "SCORE", "USAGE", "VOL", "TENURE")):
            business_importance = "critical"
        else:
            business_importance = "important"

        table_upper = table.table_name.upper()
        if "REF" in table_upper or row_count <= 100:
            dedup_mode = "reference"
        elif any(token in table_upper for token in ("INVC", "PYMT", "CDR", "ORD", "REC", "HIST", "ITEM", "USAGE")):
            dedup_mode = "event"
        else:
            dedup_mode = "entity"

        edge_case_flags = []
        if any(token in upper for token in ("AMT", "BAL", "RATE", "QTY", "VOL", "COUNT", "CNT")):
            edge_case_flags.extend(["zero", "negative", "extreme"])
        if any(token in upper for token in ("DATE", "_DT", "_TS", "TIME")):
            edge_case_flags.extend(["future", "past"])
        if (column.unique_count or 0) <= 20 and not upper.endswith("_ID"):
            edge_case_flags.append("null")

        notes = f"Local heuristic policy for domain {domain}. Dedup mode={dedup_mode}; masking={masking_strategy}; unique_ratio={unique_ratio:.3f}."
        return ColumnPolicySchema(
            column_name=column_name,
            table_name=table.table_name,
            pii_classification=pii_classification,
            sensitivity_reason=sensitivity_reason,
            masking_strategy=masking_strategy,
            constraint_profile=constraint_profile,
            business_importance=business_importance,
            edge_case_flags=list(dict.fromkeys(edge_case_flags)),
            dedup_mode=dedup_mode,
            llm_confidence=0.99,
            abbreviation_resolved=True,
            notes=notes,
        )

    def _build_relational_strategy(self, table, domain: str, policies: list[ColumnPolicySchema], relationships) -> GenerationStrategySchema:
        temporal_constraints = []
        column_names = {policy.column_name.upper(): policy.column_name for policy in policies}
        if "PLAN_STRT_DT" in column_names and "PLAN_END_DT" in column_names:
            temporal_constraints.append({"earlier_column": column_names["PLAN_STRT_DT"], "later_column": column_names["PLAN_END_DT"]})
        if "START_DT" in column_names and "END_DT" in column_names:
            temporal_constraints.append({"earlier_column": column_names["START_DT"], "later_column": column_names["END_DT"]})

        related_children = [rel for rel in relationships if rel.target_table.upper() == table.table_name.upper()]
        related_parents = [rel for rel in relationships if rel.source_table.upper() == table.table_name.upper()]
        rules = [
            "Preserve primary key uniqueness after generation.",
            "Repair foreign keys so every child key resolves to a generated parent row.",
        ]
        if temporal_constraints:
            rules.append("Enforce detected temporal ordering constraints before validation.")
        if related_children or related_parents:
            rules.append("Preserve realistic parent-child row count distributions.")

        return GenerationStrategySchema(
            table_name=table.table_name,
            domain=domain,
            tier_override="hybrid",
            temporal_constraints=temporal_constraints,
            post_generation_rules=rules,
            edge_case_injection_pct=float(self.config["generation"].get("edge_case_default_pct", 0.05)),
            notes="Relational Bayesian controller: per-table Bayesian synthesis, deterministic FK planning, post-generation repair, and explicit edge-case replay.",
        )

    def _prepare_relational_bayesian_frame(self, source_df: pd.DataFrame, masked_df: pd.DataFrame, profile) -> pd.DataFrame:
        frame = pd.DataFrame(index=source_df.index)
        for column in source_df.columns:
            frame[column] = masked_df[column] if column in masked_df.columns else source_df[column]
        return frame.copy()

    def _convert_relationships_for_rb(self, tables, relationships, rb_input_frames: dict[str, pd.DataFrame]) -> list[dict]:
        table_names = {table.table_name.upper(): table.table_name for table in tables}
        converted = []
        for rel in relationships:
            src = rel.source_table.upper()
            tgt = rel.target_table.upper()
            if src not in table_names or tgt not in table_names:
                continue
            child_table = table_names[src]
            parent_table = table_names[tgt]
            if child_table not in rb_input_frames or parent_table not in rb_input_frames:
                continue
            if rel.source_column not in rb_input_frames[child_table].columns:
                continue
            if rel.target_column not in rb_input_frames[parent_table].columns:
                continue
            converted.append({
                "parent": parent_table,
                "child": child_table,
                "parent_key": rel.target_column,
                "child_key": rel.source_column,
            })
        unique = []
        seen = set()
        for rel in converted:
            key = (rel["parent"], rel["child"], rel["parent_key"], rel["child_key"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(rel)
        return unique

    def _restore_output_columns(self, table_name: str, source_df: pd.DataFrame, masked_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> pd.DataFrame:
        output = synthetic_df.copy()
        for column in source_df.columns:
            if column in output.columns:
                continue
            fallback = masked_df[column] if column in masked_df.columns else source_df[column]
            output[column] = fallback.sample(n=len(output), replace=True, random_state=42).reset_index(drop=True)
        return output[source_df.columns].copy()

    def _coerce_output_dtypes(self, source_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> pd.DataFrame:
        coerced = synthetic_df.copy()
        for column in coerced.columns:
            if column not in source_df.columns:
                continue
            try:
                if pd.api.types.is_numeric_dtype(source_df[column]):
                    coerced[column] = pd.to_numeric(coerced[column], errors="coerce")
                elif pd.api.types.is_datetime64_any_dtype(source_df[column]):
                    coerced[column] = pd.to_datetime(coerced[column], errors="coerce")
            except Exception:
                continue
        return coerced

    def _infer_domain_name(self, table_name: str) -> str:
        upper = table_name.upper()
        if any(token in upper for token in ("CUST", "SUBSCR", "ACCT", "PLAN")):
            return "customer_management"
        if any(token in upper for token in ("INVC", "PYMT", "BLNG")):
            return "billing_finance"
        if any(token in upper for token in ("NTWK", "CELL", "CDR", "USAGE")):
            return "network_operations"
        return "general_operations"

    def _run_production_defect_scan(self, connector, relationships, table_filter, manifest) -> None:
        try:
            defect_detector = ProductionDefectDetector()
            with self.db_client.session() as session:
                rule_overrides = {
                    config.rule_key: {
                        "action_mode": config.action_mode,
                        "review_status": config.review_status,
                        "custom_failure_reason": config.custom_failure_reason,
                        "custom_severity": config.custom_severity,
                    }
                    for config in self.db_client.get_defect_rule_configs(session, self.source_name)
                }
            defect_reports = defect_detector.detect(
                engine=connector.engine,
                relationships=relationships,
                table_filter=table_filter,
                rule_overrides=rule_overrides,
            )
            payload = reports_to_api_payload(defect_reports, run_id=self.run_id, source_name=self.source_name)
            defect_path = Path(manifest.output_path) / "production_defects.json"
            defect_path.parent.mkdir(parents=True, exist_ok=True)
            defect_path.write_text(__import__("json").dumps(payload, indent=2, default=str), encoding="utf-8")
            self._log_phase_event(
                PHASE_VALIDATION,
                "production_defect_detection",
                f"Detected {payload['total_defects']} real defect rows in the source database.",
                status="completed",
                llm_insight="The backend scanned the live source database for known failure patterns and stored the report alongside the delivery artifacts.",
                details={"total_defects": payload["total_defects"], "report_path": str(defect_path)},
            )
        except Exception as exc:
            logger.warning("Production defect detection failed: %s", exc)
            self._log_phase_event(
                PHASE_VALIDATION,
                "production_defect_detection",
                "Production defect detection failed.",
                status="failed",
                details={"error": str(exc)[:300]},
            )

    def resume_from_crash(self, run_id: str):
        logger.info("Restarting relational Bayesian pipeline from the beginning for run %s", run_id)
        self.execute_pipeline(run_id)
