"""
FastAPI Backend
Hosts the REST API for the GUI Dashboard and exposes the Pipeline Orchestrator.
"""

import json
import logging
import math
import os
import threading
from datetime import datetime
from pathlib import Path

for env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(env_var, "1")

import pandas as pd
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, inspect as sqlalchemy_inspect

from config.config import get_data_source, get_data_sources, get_default_data_source, load_config

from db.client import DatabaseClient
import db.schema as db_models
from llm.model_client import get_model_client
from models import schemas
from pipeline.orchestrator_relational_bayesian import RelationalBayesianPipelineOrchestrator
from services.failed_case_service import FailedCaseScenarioService
from synthesis.production_defect_detector import ProductionDefectDetector, reports_to_api_payload

logger = logging.getLogger(__name__)

app = FastAPI(title="GAN Synthetic Data Controller")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global clients
db_client = DatabaseClient()
orchestrator = RelationalBayesianPipelineOrchestrator()
failed_case_service = FailedCaseScenarioService(db_client)

GENERATION_PHASES = [
    {
        "id": "schema_analysis",
        "label": "Analyze Schema",
        "description": "Inspect source tables, relationships, and domain structure.",
        "start": 0.0,
        "end": 20.0,
        "steps": {"schema_ingestion", "knowledge_graph_build", "domain_partitioning"},
    },
    {
        "id": "policy_reasoning",
        "label": "Profile Columns",
        "description": "Classify columns with local semantic heuristics and derive masking and dedup policies.",
        "start": 20.0,
        "end": 55.0,
        "steps": {"policy_cache_hit", "semantic_policy"},
    },
    {
        "id": "rule_planning",
        "label": "Build Relational Plan",
        "description": "Profile tables and prepare the relational Bayesian controller and repair plan.",
        "start": 55.0,
        "end": 70.0,
        "steps": {"relational_strategy", "strategy_cache_hit", "table_profile"},
    },
    {
        "id": "rule_generation",
        "label": "Generate Relational Bayesian Data",
        "description": "Fit local Bayesian table models, synthesize rows, repair constraints, and replay edge cases.",
        "start": 70.0,
        "end": 90.0,
        "steps": {
            "relational_bayesian_fit",
            "relational_generation",
            "constraint_repairs",
            "edge_case_injection",
            "deduplication",
            "generation_complete",
            "generation_failed",
        },
    },
    {
        "id": "validation_delivery",
        "label": "Validate And Package",
        "description": "Run validation checks, production defect scans, and package delivery artifacts.",
        "start": 90.0,
        "end": 100.0,
        "steps": {"validation", "production_defect_detection", "delivery"},
    },
]

GENERATION_PHASE_LOOKUP = {phase["id"]: phase for phase in GENERATION_PHASES}
GENERATION_STEP_TO_PHASE = {
    step_name: phase["id"]
    for phase in GENERATION_PHASES
    for step_name in phase["steps"]
}

STEP_TITLES = {
    "schema_ingestion": "Schema ingestion",
    "knowledge_graph_build": "Knowledge graph build",
    "domain_partitioning": "Domain partitioning",
    "policy_cache_hit": "Policy cache hit",
    "semantic_policy": "Semantic policying",
    "relational_strategy": "Relational plan creation",
    "strategy_cache_hit": "Rule plan cache hit",
    "table_profile": "Table profiling",
    "relational_bayesian_fit": "Relational Bayesian fit",
    "relational_generation": "Relational Bayesian generation",
    "constraint_repairs": "Constraint repairs",
    "edge_case_injection": "Edge case injection",
    "deduplication": "Deduplication",
    "generation_complete": "Generation complete",
    "generation_failed": "Generation failed",
    "validation": "Validation",
    "production_defect_detection": "Production defect scan",
    "delivery": "Delivery packaging",
}


@app.on_event("startup")
def startup_event():
    db_client.initialize()


# =====================================================
# Dashboard Stats
# =====================================================

@app.get("/api/dashboard/stats", response_model=schemas.DashboardStats)
def get_dashboard_stats(run_id: str | None = None):
    """Aggregate statistics for the dashboard."""
    with db_client.session() as session:
        source_name = _get_run_source_name(session, run_id) if run_id else None
        table_query = session.query(db_models.TableMetadataRecord)
        policy_query = session.query(db_models.ColumnPolicy)
        if source_name is not None:
            table_query = table_query.filter_by(source_name=source_name)
            policy_query = policy_query.filter_by(source_name=source_name)

        table_records = [
            record for record in table_query.all()
            if not _is_internal_source_table(record.table_name)
        ]
        policy_records = [
            record for record in policy_query.all()
            if not _is_internal_source_table(record.table_name)
        ]

        total_tables = len(table_records)
        domains = sorted({record.domain for record in table_records if record.domain})

        total_columns = len(policy_records)
        pii_cols = sum(
            1 for record in policy_records
            if record.pii_classification != 'none'
        )
        pending_query = session.query(db_models.HumanReviewQueue).filter(
            db_models.HumanReviewQueue.status == 'pending'
        )
        if run_id:
            pending_query = pending_query.filter(db_models.HumanReviewQueue.run_id == run_id)
        pending_review = pending_query.count()

        # Latest run
        if run_id:
            last_run = session.query(db_models.PipelineRun).filter_by(run_id=run_id).first()
        else:
            last_run = session.query(db_models.PipelineRun).order_by(
                db_models.PipelineRun.started_at.desc()
            ).first()
        run_status = last_run.status if last_run else "idle"

        # Validation pass rate
        if run_id:
            run_log = session.query(db_models.GenerationRunLog).filter_by(run_id=run_id).first()
        else:
            run_log = session.query(db_models.GenerationRunLog).order_by(
                db_models.GenerationRunLog.started_at.desc()
            ).first()
        pass_rate = 0.0
        if run_log and run_log.validation_results:
            total_checks = 0
            passed_checks = 0
            for table_results in run_log.validation_results.values():
                for r in table_results:
                    total_checks += 1
                    if r.get("passed"):
                        passed_checks += 1
            pass_rate = (passed_checks / total_checks * 100) if total_checks > 0 else 0.0

        return schemas.DashboardStats(
            total_tables=total_tables,
            total_columns=total_columns,
            columns_classified=total_columns,
            pii_columns_detected=pii_cols,
            columns_pending_review=pending_review,
            domains=domains,
            latest_run_status=run_status,
            validation_pass_rate=round(pass_rate, 1)
        )


# =====================================================
# Human Review Queue
# =====================================================

@app.get("/api/review/queue", response_model=list[schemas.ReviewQueueItem])
def get_review_queue(run_id: str | None = None, blocking_only: bool = False):
    """Get all pending flags."""
    with db_client.session() as session:
        items = db_client.get_pending_reviews(session, run_id=run_id, blocking_only=blocking_only)
        return [schemas.ReviewQueueItem(
            id=i.id,
            run_id=i.run_id,
            table_name=i.table_name or "",
            column_name=i.column_name or "",
            llm_best_guess=i.llm_best_guess,
            flag_reason=i.flag_reason or "",
            is_blocking=bool(i.is_blocking),
            status=i.status or "pending",
            reviewer_notes=i.reviewer_notes,
            reviewed_at=i.reviewed_at.isoformat() if i.reviewed_at else None,
            created_at=i.created_at.isoformat() if i.created_at else ""
        ) for i in items]


@app.post("/api/review/{item_id}/approve")
def approve_review_item(item_id: int, approval: schemas.ReviewApproval):
    """Approve LLM's best guess policy."""
    with db_client.session() as session:
        item = session.query(db_models.HumanReviewQueue).filter_by(id=item_id).first()
        if not item:
            raise HTTPException(status_code=404, detail="Review item not found")

        item.status = "approved"
        item.reviewer_notes = approval.reviewer_notes
        item.reviewed_at = datetime.utcnow()
        session.flush()

        # Write policy to ColumnPolicy
        if item.llm_best_guess:
            policy_data = dict(item.llm_best_guess)
            policy_data['pii_source'] = 'human_review'
            policy_data['source_name'] = item.source_name
            db_client.upsert_column_policy(session, policy_data)

    return {"message": "Approved", "item_id": item_id}


@app.post("/api/review/{item_id}/correct")
def correct_review_item(item_id: int, correction: schemas.ReviewCorrection):
    """Override LLM policy with human correction."""
    with db_client.session() as session:
        item = session.query(db_models.HumanReviewQueue).filter_by(id=item_id).first()
        if not item:
            raise HTTPException(status_code=404, detail="Review item not found")

        item.status = "corrected"
        item.reviewer_notes = correction.reviewer_notes
        item.reviewed_at = datetime.utcnow()
        session.flush()

        # Write corrected policy
        policy_data = correction.corrected_policy.model_dump()
        policy_data['pii_source'] = 'human_correction'
        policy_data['source_name'] = item.source_name
        db_client.upsert_column_policy(session, policy_data)

    return {"message": "Corrected", "item_id": item_id}


@app.post("/api/review/{item_id}/abbreviation")
def submit_abbreviation(item_id: int, submission: schemas.AbbreviationSubmission):
    """Submit an abbreviation expansion, writes to knowledge graph dictionary."""
    # Update in-memory knowledge graph abbreviation dictionary
    try:
        from graph.knowledge_graph import get_knowledge_graph
        kg = get_knowledge_graph()
        kg.add_abbreviation(submission.token, submission.expansion)
    except Exception as e:
        logger.warning(f"Could not update abbreviation dict: {e}")

    # Update review item
    with db_client.session() as session:
        item = session.query(db_models.HumanReviewQueue).filter_by(id=item_id).first()
        if item:
            item.status = "corrected"
            item.reviewer_notes = f"Abbreviation: {submission.token} -> {submission.expansion}. {submission.reviewer_notes or ''}"
            item.reviewed_at = datetime.utcnow()

    return {
        "message": "Abbreviation saved",
        "token": submission.token,
        "expansion": submission.expansion
    }


# =====================================================
# Pipeline Orchestration
# =====================================================

class PipelineStartRequest(schemas.BaseModel):
    table_filter: list[str] | None = None
    fast_mode: bool = False
    source_name: str | None = None


@app.get("/api/data-sources")
def list_data_sources():
    """Return configured source databases for launch-time selection."""
    config = load_config()
    default_source = get_default_data_source(config)
    sources = []
    for source in get_data_sources(config):
        try:
            engine = create_engine(source["connection_string"])
            inspector = sqlalchemy_inspect(engine)
            table_names = _visible_source_tables(inspector.get_table_names())
            table_count = len(table_names)
        except Exception:
            table_count = None
        sources.append({
            "name": source.get("name"),
            "label": source.get("label", source.get("name")),
            "description": source.get("description"),
            "dialect": source.get("dialect"),
            "backend": source.get("backend"),
            "type": source.get("type"),
            "table_count": table_count,
            "is_default": source.get("name") == default_source.get("name"),
        })
    return sources

@app.post("/api/pipeline/start")
def start_pipeline(request: PipelineStartRequest = None):
    """
    Kick off the pipeline in a separate daemon thread.
    Optional table_filter in request body: list of table names to process (for testing).
    """
    table_filter = request.table_filter if request else None
    fast_mode = request.fast_mode if request else False
    source_name = request.source_name if request else None
    run_id = orchestrator.initialize_run(table_filter=table_filter, fast_mode=fast_mode, source_name=source_name)
    t = threading.Thread(
        target=orchestrator.execute_pipeline,
        args=(run_id, table_filter, fast_mode, source_name),
        daemon=True,
    )
    t.start()
    return {
        "message": "Pipeline started",
        "run_id": run_id,
        "table_filter": table_filter,
        "fast_mode": fast_mode,
        "source_name": source_name or orchestrator.source_name,
    }


@app.post("/api/pipeline/resume/{run_id}")
def resume_pipeline(run_id: str):
    """Resume a crashed pipeline run."""
    t = threading.Thread(target=orchestrator.resume_from_crash, args=(run_id,), daemon=True)
    t.start()
    return {"message": "Pipeline resume initiated", "run_id": run_id}


@app.get("/api/pipeline/status/{run_id}", response_model=schemas.PipelineRunStatus)
def get_pipeline_status(run_id: str):
    """Get status of an active or recent pipeline run."""
    with db_client.session() as session:
        run = session.query(db_models.PipelineRun).filter_by(run_id=run_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        elapsed = 0.0
        if run.ended_at and run.started_at:
            elapsed = (run.ended_at - run.started_at).total_seconds()
        elif run.started_at:
            elapsed = (datetime.utcnow() - run.started_at).total_seconds()

        # Get domain info from run log
        run_log = session.query(db_models.GenerationRunLog).filter_by(run_id=run_id).first()
        blocking_reviews_pending = session.query(db_models.HumanReviewQueue).filter_by(
            run_id=run_id,
            status="pending",
            is_blocking=True,
        ).count()

        return schemas.PipelineRunStatus(
            run_id=run.run_id,
            source_name=run.source_name,
            status=run.status or "unknown",
            current_step=run.current_step,
            progress_pct=run.progress_pct or 0.0,
            started_at=run.started_at.isoformat() if run.started_at else "",
            elapsed_seconds=elapsed,
            domains_completed=run_log.domains_completed or [] if run_log else [],
            domains_pending=run_log.domains_pending or [] if run_log else [],
            blocking_reviews_pending=blocking_reviews_pending,
            table_filter=run.table_filter or None,
        )


@app.get("/api/pipeline/runs", response_model=list[schemas.PipelineRunStatus])
def list_pipeline_runs():
    """List recent pipeline runs."""
    with db_client.session() as session:
        runs = session.query(db_models.PipelineRun).order_by(
            db_models.PipelineRun.started_at.desc()
        ).limit(10).all()

        return [schemas.PipelineRunStatus(
            run_id=r.run_id,
            source_name=r.source_name,
            status=r.status or "unknown",
            current_step=r.current_step,
            progress_pct=r.progress_pct or 0.0,
            started_at=r.started_at.isoformat() if r.started_at else "",
            elapsed_seconds=0.0,
            blocking_reviews_pending=0,
            table_filter=r.table_filter or None,
        ) for r in runs]


# =====================================================
# Column Policies (read-only for dashboard)
# =====================================================

@app.get("/api/policies")
def get_all_policies(run_id: str | None = None, source_name: str | None = None):
    """Get all column policies for display."""
    with db_client.session() as session:
        resolved_source_name = _get_run_source_name(session, run_id) if run_id else source_name
        query = session.query(db_models.ColumnPolicy)
        if resolved_source_name is not None:
            query = query.filter_by(source_name=resolved_source_name)
        policies = query.all()
        return [{
            "id": p.id,
            "source_name": p.source_name,
            "table_name": p.table_name,
            "column_name": p.column_name,
            "pii_classification": p.pii_classification,
            "pii_source": p.pii_source,
            "sensitivity_reason": p.sensitivity_reason,
            "masking_strategy": p.masking_strategy,
            "constraint_profile": p.constraint_profile,
            "business_importance": p.business_importance,
            "edge_case_flags": p.edge_case_flags,
            "llm_confidence": p.llm_confidence,
            "dedup_mode": p.dedup_mode,
            "notes": p.notes,
        } for p in policies]


@app.get("/api/strategies")
def get_all_strategies(run_id: str | None = None, source_name: str | None = None):
    """Get all generation strategies."""
    with db_client.session() as session:
        resolved_source_name = _get_run_source_name(session, run_id) if run_id else source_name
        query = session.query(db_models.GenerationStrategy)
        if resolved_source_name is not None:
            query = query.filter_by(source_name=resolved_source_name)
        strategies = query.all()
        return [{
            "id": s.id,
            "source_name": s.source_name,
            "table_name": s.table_name,
            "domain": s.domain,
            "tier_override": s.tier_override,
            "temporal_constraints": s.temporal_constraints,
            "edge_case_injection_pct": s.edge_case_injection_pct,
        } for s in strategies]


# =====================================================
# Generation Run Log & Synthetic Data Preview
# =====================================================

def _get_output_root() -> Path:
    config = load_config()
    return Path(config.get("delivery", {}).get("output_directory", "output/synthetic"))


def _list_run_manifests() -> list[dict]:
    output_root = _get_output_root()
    if not output_root.exists():
        return []

    manifests = []
    run_dirs = sorted(
        [d for d in output_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            manifests.append({"run_dir": run_dir, "manifest": manifest})
        except Exception as exc:
            logger.warning(f"Failed to parse manifest {manifest_path}: {exc}")
    return manifests


def _read_generated_dataset(table_name: str, run_id: str | None = None):
    manifests = _list_run_manifests()
    if run_id:
        manifests = [m for m in manifests if m["run_dir"].name == run_id]

    for item in manifests:
        run_dir = item["run_dir"]
        parquet_file = run_dir / f"{table_name}.parquet"
        csv_file = run_dir / f"{table_name}.csv"

        try:
            if parquet_file.exists():
                return run_dir.name, pd.read_parquet(parquet_file)
            if csv_file.exists():
                return run_dir.name, pd.read_csv(csv_file)
        except Exception as exc:
            logger.warning(f"Failed to read generated data for {table_name} from {run_dir}: {exc}")

    return None, None


def _json_safe(value):
    """Recursively normalize NaN/inf values so API responses remain JSON-safe."""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _is_internal_source_table(table_name: str | None) -> bool:
    """Internal helper tables should stay usable in the backend, not visible in the demo."""
    return bool(table_name) and str(table_name).startswith("_")


def _visible_source_tables(table_names: list[str]) -> list[str]:
    return sorted(
        table_name for table_name in table_names
        if not _is_internal_source_table(table_name)
    )


def _get_run_source_name(session, run_id: str | None) -> str | None:
    if not run_id:
        return None
    run = session.query(db_models.PipelineRun).filter_by(run_id=run_id).first()
    return run.source_name if run else None


def _get_source_engine(source_name: str | None = None):
    config = load_config()
    source = get_data_source(source_name, config)
    return create_engine(source["connection_string"])


def _get_source_table_names(source_name: str | None = None) -> list[str]:
    try:
        engine = _get_source_engine(source_name=source_name)
        return _visible_source_tables(sqlalchemy_inspect(engine).get_table_names())
    except Exception as exc:
        logger.warning(f"Failed to inspect source database tables: {exc}")
        return []


def _build_manifest_generation_entries(run_id: str | None = None) -> list[dict]:
    entries = []
    for item in _list_run_manifests():
        run_dir = item["run_dir"]
        manifest = item["manifest"]
        manifest_run_id = manifest.get("run_id", run_dir.name)
        if run_id and manifest_run_id != run_id:
            continue
        row_counts = manifest.get("row_counts", {})
        strategies = manifest.get("generation_strategies", {})
        for table_name in manifest.get("tables_generated", []):
            entries.append({
                "run_id": manifest_run_id,
                "source_name": manifest.get("source_name"),
                "table_name": table_name,
                "tier": strategies.get(table_name, "unknown"),
                "rows_generated": row_counts.get(table_name, 0),
                "domain": "unknown",
                "status": "completed",
                "started_at": None,
                "completed_at": manifest.get("timestamp"),
            })
    return entries


def _resolve_latest_run_id(session, requested_run_id: str | None = None) -> str | None:
    """Resolve an explicit run id or fall back to the most recent pipeline run."""
    if requested_run_id:
        return requested_run_id

    latest_run = session.query(db_models.PipelineRun).order_by(
        db_models.PipelineRun.started_at.desc()
    ).first()
    return latest_run.run_id if latest_run else None


def _get_run_requested_tables(session, run_id: str | None) -> list[str]:
    """Resolve the requested table set for a run, or fall back to all source tables."""
    if not run_id:
        return _get_source_table_names()

    run = session.query(db_models.PipelineRun).filter_by(run_id=run_id).first()
    if run and run.table_filter:
        return sorted(run.table_filter)

    return _get_source_table_names(getattr(run, "source_name", None))


def _resolve_generation_phase(step_name: str, details: dict | None = None) -> str | None:
    phase_id = (details or {}).get("phase_id")
    if phase_id in GENERATION_PHASE_LOOKUP:
        return phase_id
    return GENERATION_STEP_TO_PHASE.get(step_name)


def _format_step_message(step_name: str, table_name: str | None, details: dict | None = None) -> str:
    details = details or {}
    if details.get("message"):
        return str(details["message"])

    if step_name == "llm_reasoning":
        column = details.get("column", "column")
        pii = details.get("pii", "unknown")
        masking = details.get("masking", "passthrough")
        return f"{table_name}.{column} classified as {pii} with {masking} masking."
    if step_name == "pii_detection":
        column = details.get("column", "column")
        pii_type = details.get("pii_type", "PII")
        return f"Presidio flagged {table_name}.{column} as {pii_type}."
    if step_name == "validation":
        return (
            f"{table_name} passed {details.get('passed', 0)} of "
            f"{details.get('total_checks', 0)} validation checks."
        )
    if step_name == "delivery":
        return "Packaged the delivery bundle and wrote the manifest."
    return STEP_TITLES.get(step_name, step_name.replace("_", " ").title())


def _extract_llm_insight(details: dict | None = None) -> str | None:
    details = details or {}
    for key in ("llm_insight", "reason", "root_cause", "notes"):
        value = details.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _phase_progress(progress_pct: float, phase: dict) -> float:
    start = phase["start"]
    end = phase["end"]
    if progress_pct <= start:
        return 0.0
    if progress_pct >= end:
        return 100.0
    return round(((progress_pct - start) / max(end - start, 1.0)) * 100, 1)


def _infer_current_phase_id(run, steps: list) -> str:
    if steps:
        phase_id = _resolve_generation_phase(steps[-1].step_name, steps[-1].details or {})
        if phase_id:
            return phase_id

    progress_pct = float(getattr(run, "progress_pct", 0.0) or 0.0)
    for phase in GENERATION_PHASES:
        if progress_pct <= phase["end"]:
            return phase["id"]
    return GENERATION_PHASES[-1]["id"]

@app.get("/api/generation/log")
def get_generation_log(run_id: str | None = None):
    """
    Return tier routing history for generated tables.
    Prefers live step logs and falls back to delivery manifests for older runs.
    """
    with db_client.session() as session:
        resolved_run_id = _resolve_latest_run_id(session, run_id)
        if not resolved_run_id:
            return []
        run = session.query(db_models.PipelineRun).filter_by(run_id=resolved_run_id).first()
        source_name = run.source_name if run else None

        strategies_query = session.query(db_models.GenerationStrategy)
        meta_query = session.query(db_models.TableMetadataRecord)
        if source_name is not None:
            strategies_query = strategies_query.filter_by(source_name=source_name)
            meta_query = meta_query.filter_by(source_name=source_name)

        strategies = strategies_query.all()
        step_logs = session.query(db_models.PipelineStepLog).filter(
            db_models.PipelineStepLog.run_id == resolved_run_id,
            db_models.PipelineStepLog.step_name.in_(["tier_routing", "generation_complete"])
        ).order_by(db_models.PipelineStepLog.started_at.desc()).all()
        pipeline_runs = session.query(db_models.PipelineRun).filter_by(run_id=resolved_run_id).all()
        requested_tables = _get_run_requested_tables(session, resolved_run_id)
        meta_records = meta_query.all()

        tier_map = {s.table_name: s.tier_override or "auto" for s in strategies}
        domain_map = {s.table_name: s.domain for s in strategies}
        meta_domain_map = {record.table_name: record.domain or "unknown" for record in meta_records}
        run_map = {r.run_id: r for r in pipeline_runs}

        entries = {
            (resolved_run_id, table_name): {
                "run_id": resolved_run_id,
                "table_name": table_name,
                "tier": tier_map.get(table_name, "pending"),
                "rows_generated": 0,
                "domain": meta_domain_map.get(table_name) or domain_map.get(table_name, "unknown"),
                "status": "pending",
                "started_at": run_map.get(resolved_run_id).started_at.isoformat() if run_map.get(resolved_run_id) and run_map.get(resolved_run_id).started_at else None,
                "completed_at": None,
            }
            for table_name in requested_tables
        }
        for step in reversed(step_logs):
            if not step.table_name:
                continue
            key = (step.run_id, step.table_name)
            run = run_map.get(step.run_id)
            entry = entries.get(key, {
                "run_id": step.run_id,
                "table_name": step.table_name,
                "tier": tier_map.get(step.table_name, "unknown"),
                "rows_generated": 0,
                "domain": step.domain or meta_domain_map.get(step.table_name) or domain_map.get(step.table_name, "unknown"),
                "status": "running" if run and run.status == "running" else (run.status if run else step.status),
                "started_at": run.started_at.isoformat() if run and run.started_at else None,
                "completed_at": run.ended_at.isoformat() if run and run.ended_at else None,
            })

            details = step.details or {}
            if step.step_name == "tier_routing":
                entry["tier"] = details.get("tier", entry["tier"])
                entry["rows_generated"] = entry["rows_generated"] or details.get("row_count", 0)
            elif step.step_name == "generation_complete":
                entry["tier"] = details.get("tier", entry["tier"])
                entry["rows_generated"] = details.get("rows_generated", entry["rows_generated"])
                entry["completed_at"] = step.completed_at.isoformat() if step.completed_at else entry["completed_at"]

            entries[key] = entry

    for item in _build_manifest_generation_entries(run_id=resolved_run_id):
        key = (item["run_id"], item["table_name"])
        existing = entries.get(key)
        if not existing:
            item["domain"] = meta_domain_map.get(item["table_name"]) or domain_map.get(item["table_name"], "unknown")
            entries[key] = item
            continue
        if existing.get("tier") in (None, "unknown", "auto"):
            existing["tier"] = item["tier"]
        if not existing.get("rows_generated"):
            existing["rows_generated"] = item["rows_generated"]
        if not existing.get("completed_at"):
            existing["completed_at"] = item["completed_at"]
        if item["rows_generated"]:
            existing["status"] = "completed"

    return sorted(
        entries.values(),
        key=lambda item: (
            item.get("status") != "completed",
            item.get("completed_at") or item.get("started_at") or "",
            item["run_id"],
            item["table_name"],
        ),
    )


@app.get("/api/generation/progress")
def get_generation_progress(run_id: str | None = None):
    """Return a phase-oriented realtime view of generation progress plus detailed logs."""
    with db_client.session() as session:
        resolved_run_id = _resolve_latest_run_id(session, run_id)
        if not resolved_run_id:
            return {
                "run_id": None,
                "status": "idle",
                "current_step": None,
                "progress_pct": 0.0,
                "elapsed_seconds": 0.0,
                "current_phase_id": GENERATION_PHASES[0]["id"],
                "phases": [
                    {
                        "id": phase["id"],
                        "label": phase["label"],
                        "description": phase["description"],
                        "status": "pending",
                        "progress_pct": 0.0,
                        "log_count": 0,
                        "latest_message": None,
                        "llm_insight": None,
                    }
                    for phase in GENERATION_PHASES
                ],
                "logs": [],
            }

        run = session.query(db_models.PipelineRun).filter_by(run_id=resolved_run_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        elapsed = 0.0
        if run.ended_at and run.started_at:
            elapsed = (run.ended_at - run.started_at).total_seconds()
        elif run.started_at:
            elapsed = (datetime.utcnow() - run.started_at).total_seconds()

        steps = session.query(db_models.PipelineStepLog).filter(
            db_models.PipelineStepLog.run_id == resolved_run_id
        ).order_by(
            db_models.PipelineStepLog.started_at.asc(),
            db_models.PipelineStepLog.id.asc(),
        ).limit(1000).all()

    current_phase_id = _infer_current_phase_id(run, steps)
    phase_order = {phase["id"]: index for index, phase in enumerate(GENERATION_PHASES)}
    current_phase_index = phase_order.get(current_phase_id, 0)

    normalized_logs = []
    logs_by_phase = {phase["id"]: [] for phase in GENERATION_PHASES}

    for step in steps:
        details = step.details or {}
        phase_id = _resolve_generation_phase(step.step_name, details)
        log_item = {
            "id": step.id,
            "phase_id": phase_id,
            "title": STEP_TITLES.get(step.step_name, step.step_name.replace("_", " ").title()),
            "step_name": step.step_name,
            "table_name": step.table_name,
            "domain": step.domain,
            "status": step.status,
            "message": _format_step_message(step.step_name, step.table_name, details),
            "llm_insight": _extract_llm_insight(details),
            "details": _json_safe(details),
            "started_at": step.started_at.isoformat() if step.started_at else None,
            "completed_at": step.completed_at.isoformat() if step.completed_at else None,
            "duration_seconds": step.duration_seconds,
        }
        normalized_logs.append(log_item)
        if phase_id in logs_by_phase:
            logs_by_phase[phase_id].append(log_item)

    phases = []
    for index, phase in enumerate(GENERATION_PHASES):
        phase_logs = logs_by_phase.get(phase["id"], [])
        latest_log = phase_logs[-1] if phase_logs else None

        if any(log["status"] == "failed" for log in phase_logs):
            phase_status = "failed"
        elif run.status == "completed":
            phase_status = "completed"
        elif phase_logs and index < current_phase_index:
            phase_status = "completed"
        elif phase_logs and (index == current_phase_index or any(log["status"] == "running" for log in phase_logs)):
            phase_status = "waiting_review" if run.status == "waiting_review" else "running"
        elif float(run.progress_pct or 0.0) >= phase["end"]:
            phase_status = "completed"
        else:
            phase_status = "pending"

        latest_insight = None
        for log in reversed(phase_logs):
            if log["llm_insight"]:
                latest_insight = log["llm_insight"]
                break

        phases.append({
            "id": phase["id"],
            "label": phase["label"],
            "description": phase["description"],
            "status": phase_status,
            "progress_pct": 100.0 if phase_status == "completed" else _phase_progress(float(run.progress_pct or 0.0), phase),
            "log_count": len(phase_logs),
            "latest_message": latest_log["message"] if latest_log else None,
            "llm_insight": latest_insight,
        })

    return {
        "run_id": resolved_run_id,
        "status": run.status or "unknown",
        "current_step": run.current_step,
        "progress_pct": float(run.progress_pct or 0.0),
        "elapsed_seconds": elapsed,
        "current_phase_id": current_phase_id,
        "phases": phases,
        "logs": normalized_logs,
    }


@app.get("/api/training-metrics")
def get_training_metrics(run_id: str | None = None):
    """Return live or historical model training metrics grouped by table."""
    with db_client.session() as session:
        resolved_run_id = _resolve_latest_run_id(session, run_id)
        if not resolved_run_id:
            return {"run_id": None, "tables": []}

        steps = session.query(db_models.PipelineStepLog).filter(
            db_models.PipelineStepLog.run_id == resolved_run_id,
            db_models.PipelineStepLog.step_name.in_([
                "table_profile",
                "training_start",
                "training_metric",
                "training_complete",
                "training_failed",
                "model_reuse",
                "generation_complete",
                "generation_failed",
            ]),
        ).order_by(db_models.PipelineStepLog.started_at.asc(), db_models.PipelineStepLog.id.asc()).all()

        tables = {}
        for step in steps:
            if not step.table_name:
                continue

            details = step.details or {}
            entry = tables.setdefault(step.table_name, {
                "table_name": step.table_name,
                "domain": step.domain or "unknown",
                "tier": None,
                "status": "pending",
                "model_type": None,
                "model_reused": False,
                "epochs_planned": None,
                "epochs_completed": 0,
                "metrics": [],
                "profile": {},
                "model_path": None,
                "training_mode": None,
                "match_type": None,
                "error": None,
            })

            if step.step_name == "table_profile":
                entry["profile"] = {
                    "fingerprint": details.get("fingerprint"),
                    "modeled_columns": details.get("modeled_columns", 0),
                    "structural_columns": details.get("structural_columns", 0),
                    "sensitive_columns": details.get("sensitive_columns", 0),
                }
            elif step.step_name == "training_start":
                entry["status"] = "training"
                entry["model_type"] = details.get("model_type")
                entry["epochs_planned"] = details.get("epochs")
                entry["training_mode"] = details.get("training_mode")
                entry["match_type"] = details.get("match_type")
            elif step.step_name == "training_metric":
                entry["status"] = "training"
                entry["model_type"] = details.get("model_type", entry["model_type"])
                entry["metrics"].append(_json_safe(details))
                entry["epochs_completed"] = max(entry["epochs_completed"], int(details.get("epoch", 0) or 0))
            elif step.step_name == "training_complete":
                entry["status"] = "completed"
                entry["model_type"] = details.get("model_type", entry["model_type"])
                entry["epochs_planned"] = details.get("epochs", entry["epochs_planned"])
                entry["model_path"] = details.get("model_path")
                entry["training_mode"] = details.get("training_mode", entry["training_mode"])
                entry["match_type"] = details.get("match_type", entry["match_type"])
            elif step.step_name == "training_failed":
                entry["status"] = "failed"
                entry["model_type"] = details.get("model_type", entry["model_type"])
                entry["epochs_planned"] = details.get("epochs", entry["epochs_planned"])
                entry["training_mode"] = details.get("training_mode", entry["training_mode"])
                entry["match_type"] = details.get("match_type", entry["match_type"])
                entry["error"] = details.get("error")
            elif step.step_name == "model_reuse":
                entry["status"] = "reused"
                entry["model_type"] = details.get("model_type", entry["model_type"])
                entry["model_reused"] = True
                entry["model_path"] = details.get("model_path")
                entry["match_type"] = details.get("match_type", entry["match_type"])
                entry["profile"] = {
                    **entry["profile"],
                    "fingerprint": details.get("fingerprint", entry["profile"].get("fingerprint")),
                }
            elif step.step_name == "generation_complete":
                entry["tier"] = details.get("tier", entry["tier"])
                if entry["status"] == "pending":
                    entry["status"] = "completed"
                entry["model_reused"] = bool(details.get("model_reused", entry["model_reused"]))
            elif step.step_name == "generation_failed":
                entry["tier"] = details.get("tier", entry["tier"])
                entry["status"] = "failed"
                entry["error"] = details.get("error")

        response_tables = []
        for entry in tables.values():
            metrics = entry["metrics"]
            latest_metric = metrics[-1] if metrics else {}
            response_tables.append({
                **_json_safe(entry),
                "latest_metric": _json_safe(latest_metric),
                "metric_count": len(metrics),
            })

        return {
            "run_id": resolved_run_id,
            "tables": sorted(response_tables, key=lambda item: item["table_name"]),
        }


@app.get("/api/data/tables")
def get_data_tables(run_id: str | None = None, source_name: str | None = None):
    """Return all source tables plus generated-data availability for the viewer."""
    manifest_entries = _build_manifest_generation_entries(run_id=run_id)
    latest_generated = {}
    for entry in manifest_entries:
        if _is_internal_source_table(entry["table_name"]):
            continue
        latest_generated.setdefault(entry["table_name"], entry)

    with db_client.session() as session:
        resolved_run_id = _resolve_latest_run_id(session, run_id) if run_id else None
        resolved_source_name = _get_run_source_name(session, resolved_run_id) if resolved_run_id else source_name
        source_tables = _get_run_requested_tables(session, resolved_run_id) if run_id else _get_source_table_names(resolved_source_name)
        table_meta_query = session.query(db_models.TableMetadataRecord)
        if resolved_source_name is not None:
            table_meta_query = table_meta_query.filter_by(source_name=resolved_source_name)
        table_meta = [
            record for record in table_meta_query.all()
            if not _is_internal_source_table(record.table_name)
        ]
        meta_map = {t.table_name: t for t in table_meta}

    all_tables = sorted(set(source_tables) | set(latest_generated.keys()) | set(meta_map.keys()))
    if run_id:
        all_tables = [table_name for table_name in all_tables if table_name in set(source_tables)]
    return [{
        "table_name": table_name,
        "domain": getattr(meta_map.get(table_name), "domain", None) or latest_generated.get(table_name, {}).get("domain", "unknown"),
        "source_row_count": getattr(meta_map.get(table_name), "row_count", None),
        "generated_row_count": latest_generated.get(table_name, {}).get("rows_generated"),
        "generated_run_id": latest_generated.get(table_name, {}).get("run_id"),
        "source_name": resolved_source_name or latest_generated.get(table_name, {}).get("source_name"),
        "has_source": table_name in source_tables or table_name in meta_map,
        "has_generated": table_name in latest_generated,
        "tier": latest_generated.get(table_name, {}).get("tier"),
    } for table_name in all_tables]


@app.get("/api/generated-data/{table_name}")
def get_generated_data(table_name: str, run_id: str | None = None):
    """
    Return up to 50 sample rows of generated synthetic data for a given table.
    Reads from the most recent run's output parquet/csv file.
    """
    resolved_run_id, df = _read_generated_dataset(table_name, run_id=run_id)
    if df is None:
        return {
            "table_name": table_name,
            "rows": [],
            "message": f"No generated data found for table '{table_name}'.",
        }

    rows = _json_safe(df.head(50).to_dict(orient="records"))
    return {
        "table_name": table_name,
        "run_id": resolved_run_id,
        "total_rows": len(df),
        "sample_size": len(rows),
        "columns": list(df.columns),
        "rows": rows,
    }


@app.get("/api/source-data/{table_name}")
def get_source_data(table_name: str, run_id: str | None = None, source_name: str | None = None):
    """Return up to 50 sample rows of source data for comparison."""
    try:
        resolved_source_name = source_name
        if run_id:
            with db_client.session() as session:
                resolved_source_name = _get_run_source_name(session, run_id) or resolved_source_name
        engine = _get_source_engine(resolved_source_name)
        total_rows = pd.read_sql(f'SELECT COUNT(*) AS total_rows FROM "{table_name}"', engine).iloc[0]["total_rows"]
        df = pd.read_sql(f'SELECT * FROM "{table_name}" LIMIT 50', engine)
        rows = _json_safe(df.head(50).to_dict(orient="records"))
        return {
            "table_name": table_name,
            "source_name": resolved_source_name,
            "total_rows": int(total_rows),
            "sample_size": len(rows),
            "columns": list(df.columns),
            "rows": rows,
        }
    except Exception as e:
        return {"table_name": table_name, "rows": [], "message": str(e)}


# =====================================================
# Production Defect Simulation (Edge Cases tab)
# =====================================================

def _find_run_defect_file(run_id: str | None) -> tuple[Path | None, str | None]:
    """Locate the production_defects.json file for a given run (or newest)."""
    output_root = _get_output_root()
    if not output_root.exists():
        return None, None

    if run_id:
        candidate = output_root / run_id / "production_defects.json"
        if candidate.exists():
            return candidate, run_id
        return None, None

    # Fall back to the most recently modified run that has a defect file.
    run_dirs = sorted(
        [d for d in output_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        candidate = run_dir / "production_defects.json"
        if candidate.exists():
            return candidate, run_dir.name
    return None, None


def _find_run_edge_case_preview_file(run_id: str | None) -> tuple[Path | None, str | None]:
    """Locate the edge_case_preview.json file for a given run (or newest)."""
    output_root = _get_output_root()
    if not output_root.exists():
        return None, None

    if run_id:
        candidate = output_root / run_id / "edge_case_preview.json"
        if candidate.exists():
            return candidate, run_id
        return None, None

    run_dirs = sorted(
        [d for d in output_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        candidate = run_dir / "edge_case_preview.json"
        if candidate.exists():
            return candidate, run_dir.name
    return None, None


def _build_live_generated_edge_case_payload(run_id: str | None = None) -> dict | None:
    if not getattr(orchestrator, "generated_data", None):
        return None
    if run_id and getattr(orchestrator, "run_id", None) != run_id:
        return None

    tables = []
    total_edge_cases = 0
    edge_case_counts = {}
    for table_name, df in orchestrator.generated_data.items():
        if "_edge_case" not in df.columns:
            continue
        edge_df = df[df["_edge_case"] == True].copy()
        edge_case_counts[table_name] = int(len(edge_df))
        total_edge_cases += int(len(edge_df))
        if edge_df.empty:
            continue
        preview_df = edge_df.head(15).copy()
        tables.append(
            {
                "table_name": table_name,
                "edge_case_count": int(len(edge_df)),
                "preview_row_count": int(len(preview_df)),
                "rows": _json_safe(preview_df.to_dict(orient="records")),
            }
        )

    return {
        "run_id": getattr(orchestrator, "run_id", run_id),
        "source_name": getattr(orchestrator, "source_name", None),
        "total_edge_cases": total_edge_cases,
        "tables": tables,
        "edge_case_counts": edge_case_counts,
        "message": None if total_edge_cases else "No generated edge cases were marked in the current in-memory run.",
    }


def _get_rule_override_map(source_name: str | None) -> dict[str, dict]:
    if not source_name:
        return {}
    with db_client.session() as session:
        configs = db_client.get_defect_rule_configs(session, source_name)
        return {
            config.rule_key: {
                "action_mode": config.action_mode,
                "review_status": config.review_status,
                "custom_failure_reason": config.custom_failure_reason,
                "custom_severity": config.custom_severity,
                "human_notes": config.human_notes,
                "llm_suggestion": config.llm_suggestion,
            }
            for config in configs
            if config.review_status == "approved"
        }


def _build_live_defect_payload(source_name: str | None, table_name: str | None = None) -> dict:
    config = load_config()
    source = get_data_source(source_name, config)
    resolved_source_name = source.get("name")
    engine = _get_source_engine(resolved_source_name)

    from ingestion.schema_connector import SchemaConnector
    from ingestion.sqlglot_parser import DDLParser
    from ingestion.querylog_miner import QueryLogMiner

    connector = SchemaConnector(source["connection_string"])
    tables = connector.extract_schema()
    table_names = {table.table_name.upper() for table in tables}

    ddl_dir = config.get("ingestion", {}).get("ddl_directory", "datasets/ddl")
    query_dir = config.get("ingestion", {}).get("query_log_directory", "datasets/query_logs")
    relationships = DDLParser(ddl_dir).parse_relationships() + QueryLogMiner(query_dir).mine_relationships()
    relationships = [
        rel for rel in relationships
        if rel.source_table.upper() in table_names and rel.target_table.upper() in table_names
    ]

    rule_overrides = _get_rule_override_map(resolved_source_name)
    detector = ProductionDefectDetector()
    reports = detector.detect(
        engine=engine,
        relationships=relationships,
        table_filter=[table_name] if table_name else None,
        rule_overrides=rule_overrides,
    )
    return reports_to_api_payload(
        reports,
        run_id=None,
        source_name=resolved_source_name,
    )


def _build_defect_rule_prompt(rule: dict, action_mode: str, human_notes: str) -> str:
    return f"""
You are reviewing a configurable production-defect rule for a synthetic telecom data system.

Rule key: {rule['rule_key']}
Source table: {rule['table_name']}
Column: {rule['column_name']}
Defect type: {rule['defect_type']}
Default severity: {rule['default_severity']}
Default failure reason: {rule['default_failure_reason']}

Requested human action: {action_mode}
Human notes: {human_notes or 'No extra notes provided.'}

Decide whether this rule should still be flagged as a defect, allowed as valid business data, or customized.
If customized, rewrite the failure reason and severity to match the human context.
Also provide one concise note about how this should influence edge-case generation or review.
"""


@app.get("/api/edge-cases/production-defects")
def get_production_defects(
    run_id: str | None = None,
    table_name: str | None = None,
    source_name: str | None = None,
    live: bool = False,
):
    """
    Return the production-defect report for a completed run.

    Each defect captures:
      - the column + value that would fail in prod
      - the production validation that would reject it
      - downstream/child rows affected via declared FKs
    """
    if live or (source_name and not run_id):
        payload = _build_live_defect_payload(source_name, table_name=table_name)
        payload["run_id"] = run_id
        return _json_safe(payload)

    defect_file, resolved_run_id = _find_run_defect_file(run_id)
    if defect_file is None:
        return {
            "run_id": run_id,
            "total_defects": 0,
            "tables": [],
            "message": (
                "No production-defect report available yet. Run the pipeline first — "
                "the simulator runs right after the delivery phase."
            ),
        }

    try:
        payload = json.loads(defect_file.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Corrupt defect report: {exc}")

    payload["run_id"] = resolved_run_id
    payload = _json_safe(payload)

    if table_name:
        payload["tables"] = [
            t for t in payload.get("tables", [])
            if t.get("table_name", "").upper() == table_name.upper()
        ]
        payload["total_defects"] = sum(
            t.get("defect_count", 0) for t in payload["tables"]
        )
    return payload


@app.get("/api/edge-cases/generated-preview")
def get_generated_edge_case_preview(run_id: str | None = None):
    """Return generated synthetic rows that were explicitly marked as edge cases."""
    live_payload = _build_live_generated_edge_case_payload(run_id=run_id)
    if live_payload is not None:
        return live_payload

    preview_file, resolved_run_id = _find_run_edge_case_preview_file(run_id)
    if preview_file is None:
        return {
            "run_id": run_id,
            "total_edge_cases": 0,
            "tables": [],
            "message": "No generated edge-case preview is available yet. Run the pipeline to completion first.",
        }

    try:
        payload = json.loads(preview_file.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Corrupt edge-case preview: {exc}")

    payload["run_id"] = resolved_run_id
    return _json_safe(payload)


@app.get("/api/edge-cases/rules")
def get_defect_rule_catalog(source_name: str | None = None):
    """Return the configurable production-defect rules merged with any saved overrides."""
    config = load_config()
    source = get_data_source(source_name, config)
    resolved_source_name = source.get("name")
    detector = ProductionDefectDetector()
    catalog = detector.get_rule_catalog()
    overrides = _get_rule_override_map(resolved_source_name)

    merged = []
    for rule in catalog:
        override = overrides.get(rule["rule_key"], {})
        merged.append(
            {
                **rule,
                "source_name": resolved_source_name,
                "action_mode": override.get("action_mode", "flag"),
                "review_status": override.get("review_status", "pending"),
                "llm_suggestion": override.get("llm_suggestion"),
                "human_notes": override.get("human_notes"),
                "custom_failure_reason": override.get("custom_failure_reason"),
                "custom_severity": override.get("custom_severity"),
            }
        )

    return {
        "source_name": resolved_source_name,
        "rules": merged,
    }


@app.post("/api/edge-cases/rules/{rule_key}/analyze")
def analyze_defect_rule(rule_key: str, request: schemas.DefectRuleProposalRequest):
    """Ask the LLM for a source-specific recommendation for a defect rule customization."""
    detector = ProductionDefectDetector()
    rule = next((item for item in detector.get_rule_catalog() if item["rule_key"] == rule_key.upper()), None)
    if not rule:
        raise HTTPException(status_code=404, detail="Defect rule not found")

    try:
        model_client = get_model_client()
        suggestion = model_client.invoke(
            prompt=_build_defect_rule_prompt(rule, request.action_mode, request.human_notes),
            output_schema=schemas.DefectRuleSuggestionSchema,
            retry_on_failure=True,
        )
    except Exception as exc:
        logger.warning("Defect rule LLM analysis failed for %s: %s", rule_key, exc)
        suggestion = schemas.DefectRuleSuggestionSchema(
            rule_key=rule_key.upper(),
            recommended_action=request.action_mode,
            rationale="LLM recommendation unavailable. Human notes were saved and manual approval can still be applied.",
            adjusted_failure_reason=request.human_notes or rule["default_failure_reason"],
            adjusted_severity=rule["default_severity"],
            edge_case_guidance="Apply human-reviewed guidance for this source until the LLM is available again.",
            confidence=0.0,
        )

    return {"source_name": request.source_name, "rule_key": rule_key.upper(), "suggestion": suggestion.model_dump()}


@app.post("/api/edge-cases/rules/{rule_key}/approve")
def approve_defect_rule(rule_key: str, request: schemas.DefectRuleApprovalRequest):
    """Approve and apply a production-defect rule override for a source."""
    detector = ProductionDefectDetector()
    rule = next((item for item in detector.get_rule_catalog() if item["rule_key"] == rule_key.upper()), None)
    if not rule:
        raise HTTPException(status_code=404, detail="Defect rule not found")

    with db_client.session() as session:
        existing = {
            config.rule_key: config
            for config in db_client.get_defect_rule_configs(session, request.source_name)
        }.get(rule_key.upper())

        suggestion = existing.llm_suggestion if existing else None
        db_client.upsert_defect_rule_config(
            session,
            {
                "source_name": request.source_name,
                "rule_key": rule_key.upper(),
                "table_name": rule["table_name"],
                "column_name": rule["column_name"],
                "defect_type": rule["defect_type"],
                "default_failure_reason": rule["default_failure_reason"],
                "default_severity": rule["default_severity"],
                "action_mode": request.action_mode,
                "review_status": "approved",
                "llm_suggestion": suggestion,
                "human_notes": request.human_notes,
                "custom_failure_reason": request.custom_failure_reason,
                "custom_severity": request.custom_severity,
            },
        )

    return {
        "message": "Defect rule override approved",
        "rule_key": rule_key.upper(),
        "source_name": request.source_name,
        "action_mode": request.action_mode,
    }


@app.post("/api/edge-cases/rules/{rule_key}/reset")
def reset_defect_rule(rule_key: str, source_name: str):
    """Remove a saved production-defect rule override."""
    with db_client.session() as session:
        db_client.delete_defect_rule_config(session, source_name, rule_key.upper())
    return {"message": "Defect rule override reset", "rule_key": rule_key.upper(), "source_name": source_name}


@app.get("/api/failed-cases/tables")
def get_failed_case_tables(source_name: str | None = None):
    """Return source tables that can be used as the root of a failed-case scenario."""
    return failed_case_service.list_traceable_tables(source_name or get_default_data_source(load_config()).get("name"))


@app.get("/api/failed-cases/values")
def get_failed_case_values(
    source_name: str,
    table_name: str,
    id_column: str,
    search: str | None = None,
):
    """Return candidate ID values for the failed-case root selector."""
    return failed_case_service.list_id_values(source_name, table_name, id_column, search=search)


@app.get("/api/failed-cases/trace")
def trace_failed_case(
    source_name: str,
    table_name: str,
    id_column: str,
    id_value: str,
):
    """Trace a failed-case root ID across upstream and downstream related rows."""
    try:
        return failed_case_service.trace_case(source_name, table_name, id_column, id_value)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/failed-cases/generate")
def generate_failed_case(request: schemas.FailedCaseRequest):
    """Generate a synthetic replica bundle for a selected failed-case ID."""
    try:
        return failed_case_service.generate_synthetic_case(
            request.source_name,
            request.table_name,
            request.id_column,
            request.id_value,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# =====================================================
# Pipeline Activity Log
# =====================================================

@app.get("/api/pipeline/activity-log")
def get_pipeline_activity_log(run_id: str | None = None):
    """
    Return step-by-step activity log from the pipeline.
    Reads from the pipeline_step_log table.
    """
    with db_client.session() as session:
        query = session.query(db_models.PipelineStepLog)
        if run_id:
            query = query.filter_by(run_id=run_id)
        steps = query.order_by(
            db_models.PipelineStepLog.started_at.desc()
        ).limit(200).all()

        return [{
            "id": s.id,
            "run_id": s.run_id,
            "step_name": s.step_name,
            "domain": s.domain,
            "table_name": s.table_name,
            "status": s.status,
            "details": s.details,
            "started_at": s.started_at.isoformat() if s.started_at else None,
            "completed_at": s.completed_at.isoformat() if s.completed_at else None,
            "duration_seconds": s.duration_seconds,
        } for s in steps]


# =====================================================
# Knowledge Graph Visualization
# =====================================================

def _build_graph_snapshot_for_source(source_name: str | None) -> dict:
    """
    Build a lightweight graph snapshot directly from the source database + DDL
    parser, without touching the main in-memory knowledge graph. This lets the
    frontend show a correct graph for any configured source regardless of which
    source was most recently run through the pipeline.
    """
    from ingestion.schema_connector import SchemaConnector
    from ingestion.sqlglot_parser import DDLParser

    config = load_config()
    source = get_data_source(source_name, config)
    resolved_source = source.get("name")

    connector = SchemaConnector(source["connection_string"])
    tables = connector.extract_schema()

    ddl_dir = config.get("ingestion", {}).get("ddl_directory", "datasets/ddl")
    ddl_parser = DDLParser(ddl_dir)
    all_rels = ddl_parser.parse_relationships()

    table_name_set = {t.table_name.upper() for t in tables}
    relevant_rels = [
        r for r in all_rels
        if r.source_table.upper() in table_name_set and r.target_table.upper() in table_name_set
    ]

    # Pull persisted domain / PII information where available.
    domain_map: dict[str, str] = {}
    pii_counts: dict[str, int] = {}
    try:
        with db_client.session() as session:
            meta_query = session.query(db_models.TableMetadataRecord)
            policy_query = session.query(db_models.ColumnPolicy)
            if resolved_source is not None:
                meta_query = meta_query.filter_by(source_name=resolved_source)
                policy_query = policy_query.filter_by(source_name=resolved_source)
            for record in meta_query.all():
                if record.domain:
                    domain_map[record.table_name] = record.domain
            for policy in policy_query.all():
                if policy.pii_classification and policy.pii_classification not in ("none", "not_pii"):
                    pii_counts[policy.table_name] = pii_counts.get(policy.table_name, 0) + 1
    except Exception as exc:
        logger.warning(f"Failed to load persisted graph metadata for source {resolved_source}: {exc}")

    def _heuristic_domain(name: str) -> str:
        upper = name.upper()
        if any(kw in upper for kw in ("CUST", "SUBSCR", "SVC_PLAN", "ADDR", "CNTCT", "IDENT")):
            return "customer_management"
        if any(kw in upper for kw in ("BLNG", "INVC", "PYMT", "USAGE", "CDR", "ORDER", "ORD", "PRICE", "PAYMENT")):
            return "billing_revenue"
        if any(kw in upper for kw in ("NTWK", "CELL", "WRK_ORD", "INCDT", "FIELD", "AGT", "PROD", "PRODUCT")):
            return "network_operations"
        return "general"

    nodes = []
    for table in tables:
        name = table.table_name
        nodes.append({
            "id": name,
            "label": name,
            "domain": domain_map.get(name) or _heuristic_domain(name),
            "row_count": table.row_count or 0,
            "column_count": table.column_count or 0,
            "pii_columns": pii_counts.get(name, 0),
        })

    edges = []
    for rel in relevant_rels:
        edges.append({
            "source": rel.source_table,
            "target": rel.target_table,
            "source_column": rel.source_column,
            "target_column": rel.target_column,
            "relationship_type": getattr(rel, "relationship_type", "FK") or "FK",
        })

    return {"source_name": resolved_source, "nodes": nodes, "edges": edges}


def _filter_graph_to_focus(graph: dict, focus_table: str | None, hops: int = 1) -> dict:
    """Restrict a graph snapshot to a focus table and its N-hop neighbors."""
    if not focus_table:
        return graph

    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    node_index = {n["id"]: n for n in nodes}
    if focus_table not in node_index:
        # Case-insensitive match for convenience.
        match = next((n for n in nodes if n["id"].upper() == focus_table.upper()), None)
        if not match:
            return {"source_name": graph.get("source_name"), "nodes": [], "edges": [], "focus_table": focus_table}
        focus_table = match["id"]

    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge["source"], set()).add(edge["target"])
        adjacency.setdefault(edge["target"], set()).add(edge["source"])

    visited = {focus_table}
    frontier = {focus_table}
    for _ in range(max(hops, 0)):
        next_frontier = set()
        for node in frontier:
            for neighbor in adjacency.get(node, set()):
                if neighbor not in visited:
                    next_frontier.add(neighbor)
        visited.update(next_frontier)
        frontier = next_frontier

    kept_nodes = [dict(n, _focused=(n["id"] == focus_table)) for n in nodes if n["id"] in visited]
    kept_edges = [e for e in edges if e["source"] in visited and e["target"] in visited]
    return {
        "source_name": graph.get("source_name"),
        "nodes": kept_nodes,
        "edges": kept_edges,
        "focus_table": focus_table,
    }


@app.get("/api/graph")
def get_graph_data(
    source_name: str | None = None,
    run_id: str | None = None,
    focus_table: str | None = None,
    hops: int = 1,
):
    """
    Return a graph snapshot (nodes + edges) for the requested source.

    - If ``run_id`` is supplied, the snapshot resolves to that run's source.
    - If ``source_name`` is supplied, the snapshot is built from that source.
    - If neither is given, the default source from config.yaml is used.
    - ``focus_table`` restricts the snapshot to that table plus ``hops``-hop neighbors.
    """
    try:
        resolved_source = source_name
        if run_id and not resolved_source:
            with db_client.session() as session:
                resolved_source = _get_run_source_name(session, run_id)

        snapshot = _build_graph_snapshot_for_source(resolved_source)
        if focus_table:
            snapshot = _filter_graph_to_focus(snapshot, focus_table, hops=hops)
        return snapshot
    except Exception as e:
        logger.exception("Failed to build graph snapshot")
        return {"nodes": [], "edges": [], "error": str(e)}


@app.get("/api/graph/table/{table_name}")
def get_table_graph_detail(table_name: str):
    """Return detailed column-level graph data for a specific table."""
    try:
        from graph.knowledge_graph import get_knowledge_graph
        kg = get_knowledge_graph()
        schema_json = kg.get_table_schema(table_name)
        relationships_json = kg.get_relationships(table_name)
        downstream_json = kg.get_downstream_tables(table_name)
        domain = kg.get_domain(table_name)

        return {
            "table_name": table_name,
            "domain": domain,
            "schema": json.loads(schema_json) if schema_json and "not found" not in schema_json else {},
            "relationships": json.loads(relationships_json),
            "downstream_tables": json.loads(downstream_json),
        }
    except Exception as e:
        return {"error": str(e)}
