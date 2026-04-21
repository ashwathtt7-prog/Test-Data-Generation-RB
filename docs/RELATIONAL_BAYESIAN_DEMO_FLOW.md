# Relational Bayesian Demo Flow

This document explains the methodology used in the separate Relational Bayesian app running from:

- Frontend: `http://127.0.0.1:5174`
- Backend: `http://127.0.0.1:8002`

## One-line summary

The pipeline reads a multi-table enterprise database, understands the table relationships, generates synthetic rows with a CPU-friendly Relational Bayesian method, repairs any structural issues, replays important edge cases, validates the result, and then packages the output for delivery.

## Demo flow diagram

```mermaid
flowchart TD
    A["1. Source Database Ingestion<br/>Read tables, columns, datatypes, row counts"] --> B["2. Relationship Extraction<br/>DDL parser + query log miner + schema graph"]
    B --> C["3. Relational Controller<br/>Topological order, PK/FK map, child-per-parent planning"]
    C --> D["4. Local Semantic Profiling<br/>Heuristics infer masking, business importance, dedup mode, edge-case flags"]
    D --> E["5. Relational Bayesian Generation<br/>Fit one Bayesian model per table and sample synthetic rows"]
    E --> F["6. Deterministic Repair Layer<br/>FK stitching, allowed values, temporal fixes, uniqueness fixes"]
    F --> G["7. Explicit Edge-Case Replay<br/>Inject or replay rare cases after baseline generation"]
    G --> H["8. Deduplication<br/>Entity / reference / event-aware cleanup"]
    H --> I["9. Validation<br/>Statistical fidelity, privacy, lineage, business rules"]
    I --> J["10. Delivery Packaging<br/>Write synthetic tables + manifest + validation evidence"]
```

## What each step is doing

### 1. Source database ingestion

The pipeline connects to the chosen source database and reads:

- table names
- column names
- datatypes
- row counts
- basic source statistics

This is the foundation for everything else.

### 2. Relationship extraction

The system builds the dependency picture from three inputs:

- direct schema inspection
- DDL parsing
- query-log mining

That gets loaded into the in-memory graph so the system knows which tables are parents, children, and peers.

### 3. Relational controller

This is the control layer of the methodology.

It decides:

- which tables must be generated first
- which tables depend on parent keys
- how child rows should attach to parent rows
- how many child rows each parent should roughly have

This is why the method works well for multi-table enterprise data.

### 4. Local semantic profiling

This clone does not use a hosted LLM.

Instead it uses local heuristics on:

- column names
- data types
- min/max values
- null patterns
- low-cardinality value sets

From that it assigns:

- masking strategy
- business importance
- dedup mode
- edge-case flags

So this stage answers: "what does this column represent and how should we treat it?"

### 5. Relational Bayesian generation

This is the core generator.

For each table:

- a Bayesian single-table model learns the table’s value distributions
- the controller learns child-per-parent count behavior
- root tables are generated first
- child tables are generated next
- fresh synthetic primary keys are created
- foreign keys are assigned so they always point to valid generated parents

In simple terms:

- Bayesian model learns what a row should look like
- relational controller learns how rows across tables should connect

### 6. Deterministic repair layer

After baseline generation, the system repairs structural issues.

This includes:

- FK stitching
- allowed-value correction
- temporal ordering fixes
- uniqueness repairs

This is important because even a strong generator can still create rows that need enterprise-safe cleanup.

### 7. Explicit edge-case replay

This stage is there because rare cases matter in enterprise testing.

Examples:

- negative balance scenarios
- out-of-range but valid ages
- rare status combinations
- failed order patterns

Instead of hoping the generator always preserves those perfectly, the pipeline explicitly replays or injects them after baseline generation.

### 8. Deduplication

Rows are then deduplicated using the semantic mode assigned earlier:

- `entity` for unique business objects
- `reference` for lookup/reference tables
- `event` for transactions and activity records

This keeps the output realistic without over-collapsing event data.

### 9. Validation

The pipeline validates the output on multiple axes:

- statistical fidelity
- privacy / leakage risk
- lineage and FK integrity
- business rules

So the result is not just synthetic, but also checked for enterprise usability.

### 10. Delivery packaging

Finally, the system writes:

- synthetic output tables
- manifest files
- validation evidence
- delivery metadata

That becomes the final handoff artifact.

## Presenter version: 30-second explanation

You can explain it like this:

> We first read the full relational schema and build a dependency graph of the tables. Then a relational controller decides the correct generation order and how parent-child row counts should behave. A Relational Bayesian model generates synthetic rows table by table, while preserving realistic distributions and valid foreign-key relationships. After that, we run deterministic repair, explicit edge-case replay, deduplication, and full validation before packaging the final synthetic dataset.

## Presenter version: why this methodology was chosen

You can explain it like this:

> We chose this method because it is fully local, CPU-friendly, multi-table aware, and easier to control than a pure deep-learning approach. The Bayesian layer gives us strong statistical fidelity, while the relational controller guarantees parent-child integrity. The repair and edge-case layers make it practical for enterprise test-data generation, where structural correctness and rare operational scenarios are both important.

## The key message for the demo

This methodology separates the problem into four parts:

- understand the schema
- generate realistic rows
- preserve relationships
- validate and replay important edge cases

That separation is the main reason it is practical for enterprise synthetic data generation.
