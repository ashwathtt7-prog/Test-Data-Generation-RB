# Relational Bayesian Variant

This clone replaces the original LLM-led rule-based generation path with a local-first methodology:

1. Schema ingestion and relationship extraction
2. Local semantic policying with deterministic heuristics
3. Relational Bayesian generation
4. Deterministic repair, validation, and delivery
5. Explicit edge-case replay after baseline generation

## Core methodology

### Relational controller

The relational controller is responsible for:

- topological parent-child generation order
- primary-key regeneration
- foreign-key assignment
- child-per-parent count preservation

It uses the extracted FK graph and routes tables in dependency order.

### Relational Bayesian generation

For each table:

- a Bayesian single-table model learns marginals and numeric correlations
- the controller learns child-per-parent count distributions
- synthetic tables are generated in topological order
- child tables are assigned valid parent keys

This gives:

- strong CPU performance
- exact FK validity after repair
- good column distribution fidelity
- good tail preservation

### Local semantic policies

This clone does not call any hosted LLM.

Instead it creates local semantic policies from:

- column names
- data types
- null rates
- min/max values
- top sampled values
- table role heuristics

These policies drive:

- masking strategy
- dedup mode
- business importance
- edge-case flags

### Repair and validation

After generation the pipeline still performs:

- FK stitching
- allowed-value repair
- temporal constraint repair
- entity uniqueness repair
- deduplication
- statistical validation
- privacy validation
- lineage validation
- business-rule validation

### Edge-case replay

The baseline relational Bayesian output is followed by explicit edge-case replay using configured edge-case flags.

This keeps the “tail cases matter” requirement in the system instead of assuming the Bayesian model will preserve every rare production scenario on its own.

## Why this clone exists

This clone is isolated from the main workspace so the current application stays untouched while we test a new methodology that is:

- fully local
- CPU-friendly
- multi-table aware
- easier to defend under security constraints

## Current status

The clone has been tested end to end on `demo_showcase` and successfully generated:

- `DEMO_CUSTOMER`
- `DEMO_PRODUCT`
- `DEMO_ORDER`
- `DEMO_ORDER_ITEM`

The UI progress labels in this clone were updated to reflect the Relational Bayesian methodology.
