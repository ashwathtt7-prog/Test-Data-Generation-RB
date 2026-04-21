# Gemma Hybrid Benchmark

This folder contains a standalone benchmark for a local-LLM-assisted hybrid synthesis approach.

Method:

1. Use heuristics first to classify obvious structural columns.
2. Use local `gemma4:e4b` through Ollama only for ambiguous columns.
3. Generate structural columns with deterministic rules.
4. Generate modeled columns with the existing CPU-friendly Bayesian table model.
5. Use a relational controller for parent/child ordering and valid foreign keys.

This keeps all data local and lets us measure:

- synthesis quality
- relational integrity
- local LLM overhead
- total CPU performance

Main entrypoint:

- `run_benchmark.py`

