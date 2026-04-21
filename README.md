# Relational Bayesian Synthetic Test Data Generation

This repository is the Relational Bayesian variant of the synthetic data platform. It exposes a FastAPI backend plus a React dashboard that ingest real schemas, infer table relationships, build a NetworkX knowledge graph, and generate multi-table synthetic data using a local-first relational Bayesian pipeline.

Core methodology reference:
- [docs/RELATIONAL_BAYESIAN_SYSTEM.md](docs/RELATIONAL_BAYESIAN_SYSTEM.md)

Presentation helpers:
- [docs/relational_bayesian_flow.html](docs/relational_bayesian_flow.html)
- [docs/bayesian_network_synthesis_flow.html](docs/bayesian_network_synthesis_flow.html)

## What Changed In This Branch

- The backend now launches `RelationalBayesianPipelineOrchestrator` from `api/main.py`.
- The main generation path is local-first and relational-bayesian rather than the older LLM-led CTGAN/TVAE-first flow.
- The core pipeline does not require a hosted LLM to run synthetic generation.
- The UI phases have been renamed to reflect the relational-bayesian flow.
- Additional demo datasets are configured alongside the telecom sources.

## Verified Local Run Notes

These paths were smoke-tested in this workspace:

- `python -m uvicorn api.main:app --host 127.0.0.1 --port 8001`
- `cd frontend && npm run build`
- `POST /api/pipeline/start` with `{"source_name":"demo_showcase","fast_mode":true}` completed successfully

Important runtime note:

- Cold backend startup is slow on first import in this branch. Expect roughly 60-90 seconds before `uvicorn` is ready, especially on Windows, because of the heavy ML/NLP import stack.

## Prerequisites

Minimum toolchain:

- Python 3.10+
- pip 21+
- Node.js 18+
- npm 8+
- Git

Recommended optional components:

- Neo4j 5.x if you want external graph storage instead of the built-in NetworkX fallback
- Ollama if you want local LLM-backed helper features outside the main pipeline

## Quick Start

All commands below assume you are in the repo root.

### 1. Clone

```bash
git clone <repo-url>
cd Test-Data-Generation-RB
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows CMD:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install the spaCy model used by Presidio

```bash
python -m spacy download en_core_web_lg
```

If bandwidth is tight, `en_core_web_sm` can work for local experimentation, but the config currently points at `en_core_web_lg` in `config/config.yaml`.

### 5. Install DuckDB support if it was not pulled in automatically

```bash
pip install duckdb duckdb_engine
```

### 6. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Seed Data And Demo Databases

The repo is already set up around local demo databases and Parquet-backed sources. If you want to regenerate them from scratch:

```bash
python datasets/generate_seed_data.py
python datasets/inject_production_defects.py
```

Additional demo generators are also present:

- `datasets/generate_banking_ops_data.py`
- `datasets/generate_healthcare_claims_data.py`
- `datasets/generate_manufacturing_ops_data.py`

## Running The Application

### Backend

Run the API on port `8001`:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

Endpoints:

- API root: [http://127.0.0.1:8001](http://127.0.0.1:8001)
- Swagger: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

Notes:

- Keep the backend on port `8001`; the frontend expects that base URL.
- On cold start, wait for `Application startup complete.` before testing endpoints.

### Frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

Open:

- Dashboard: [http://localhost:5173](http://localhost:5173)

## Available Configured Data Sources

Defined in `config/config.yaml`:

- `telecom_sqlite` - 22-table SQLite OLTP telecom schema
- `telecom_duckdb_dw` - 22-table DuckDB warehouse
- `telecom_parquet_lake` - 22-table DuckDB-over-Parquet lake
- `demo_showcase` - 4-table retail demo
- `healthcare_claims` - 5-table healthcare demo
- `banking_ops` - 5-table banking demo
- `manufacturing_ops` - 5-table manufacturing demo

The default source is `telecom_sqlite`.

## Fastest Smoke Test

If you just want to prove the branch runs end to end without opening the UI:

1. Start the backend.
2. In another terminal, launch the small demo run.

PowerShell:

```powershell
$body = '{"source_name":"demo_showcase","fast_mode":true}'
$start = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8001/api/pipeline/start' -ContentType 'application/json' -Body $body
$start
Invoke-RestMethod -Uri ("http://127.0.0.1:8001/api/pipeline/status/" + $start.run_id)
```

Typical successful result:

- `status = completed`
- `current_step = Completed`
- `progress_pct = 100`

## Running Through The UI

1. Start the backend on port `8001`.
2. Start the frontend with `npm run dev`.
3. Open the dashboard.
4. Choose a data source.
5. Click the pipeline execution action.
6. Watch the relational-bayesian phases:

   - Analyze Schema
   - Profile Columns
   - Build Relational Plan
   - Generate Relational Bayesian Data
   - Validate And Package

## Running Via Python

For direct local invocation:

```python
from pipeline.orchestrator_relational_bayesian import RelationalBayesianPipelineOrchestrator

o = RelationalBayesianPipelineOrchestrator()
run_id = o.initialize_run(source_name="demo_showcase")
o.execute_pipeline(run_id=run_id, source_name="demo_showcase", fast_mode=True)
```

## Architecture Summary

High-level flow:

1. Source schema and table stats are read with SQLAlchemy and pandas.
2. Declared relationships are parsed from DDL using `sqlglot`.
3. Additional legacy relationships are inferred from SQL query logs.
4. The merged relationships are organized in an in-memory NetworkX knowledge graph.
5. The relational controller decides dependency order, PK/FK behavior, and child-per-parent counts.
6. A Bayesian-style single-table model is fit for each table.
7. Synthetic tables are sampled, repaired, validated, and packaged.

## Repository Layout

```text
api/                 FastAPI backend and REST endpoints
config/              YAML configuration and domain overrides
datasets/            Seed data, demo generators, DDL, and query logs
db/                  SQLAlchemy models and operational DB access
delivery/            Output packaging and manifests
docs/                Methodology and presentation docs
frontend/            React + Vite dashboard
graph/               NetworkX knowledge graph helpers
ingestion/           Schema extraction, DDL parsing, query-log mining
intelligence/        Local heuristics and optional helper intelligence flows
models/              Pydantic schemas
pipeline/            Orchestrators, including the relational-bayesian variant
research/            Experimental synthesizers and benchmark assets
services/            Higher-level backend services
synthesis/           Masking, validation, edge cases, dedup, structural helpers
```

## Troubleshooting

Common issues:

- `ModuleNotFoundError: No module named 'community'`
  Install `python-louvain`

- `ModuleNotFoundError: No module named 'duckdb_engine'`
  Install `duckdb duckdb_engine`

- `spaCy` model load failure
  Run `python -m spacy download en_core_web_lg`

- Backend looks hung during startup
  Wait longer on first import; cold start can take over a minute in this branch

- Frontend cannot reach backend
  Make sure the API is running on `127.0.0.1:8001`

- Neo4j not running
  The system still works with NetworkX fallback

- TensorFlow / oneDNN warnings during startup
  These warnings are noisy but not fatal for local development

## Tech Stack

Backend:

- FastAPI
- SQLAlchemy
- pandas
- sqlglot
- NetworkX
- Presidio + spaCy
- SciPy
- SDV ecosystem dependencies retained in the repo

Frontend:

- React 19
- Vite
- Axios
- Tailwind CSS

Data sources:

- SQLite
- DuckDB
- Parquet via DuckDB
