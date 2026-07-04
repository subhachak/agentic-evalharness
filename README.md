# Agentic Eval Harness

Framework-agnostic evaluation and regression-gating infrastructure for multi-agent AI systems.

Most agentic tooling optimizes for orchestration. This optimizes for **proof** — repeatable,
CI-integrated scoring, MAST-taxonomy failure classification, and regression detection that works
the same way whether your agents run on LangGraph, CrewAI, or MS Agent Framework.

## Why this exists

Enterprise AI buyers increasingly ask "how do you know your agent didn't regress?" — and most
teams have no standardized answer. This harness treats evaluation as first-class infrastructure,
the way unit testing is for traditional software: pluggable, config-driven, and CI-native from day one.

## Quickstart

```bash
pip install -e .
evalharness run --trace examples/sample_trace.json --config examples/config.yaml
```

Exit code `0` = gate passed. Exit code `1` = gate failed (CI-friendly).

## What v0.1 includes

- **Multi-axis scorer**: precision, recall, false-positive count, latency, cost — each independently pluggable
- **Canary category breakdown**: per-category scoring, the source data for a failure-mode heatmap
- **LangGraph adapter**: normalizes LangGraph-style run logs into a unified `EvalCase` schema
- **YAML threshold gates**: pass/fail criteria as config, not code
- **MAST failure classification (v0 heuristic)**: maps failing cases to the 14 MAST failure modes;
  swap in an LLM-judge behind the same interface for v1
- **SQLite run history + regression diffing**: every run persisted with git SHA, diffed against the prior run

## Architecture

```
Raw trace → Framework Adapter → Unified EvalCase schema
    → Multi-Axis Scorer → Threshold Gate → Pass/Fail
    → MAST Classifier → Failure mode heatmap
    → Run History (SQLite) → Regression diff vs. last run
```

Core engine never imports a framework-specific library — only adapters do. Adding a new framework
means implementing `FrameworkAdapter.adapt()`; nothing else changes.

## Extending it

- **New framework?** Subclass `evalharness.adapters.base.FrameworkAdapter`, register it in `cli.py`'s `ADAPTERS` dict.
- **New scoring axis?** Implement the `Scorer` protocol in `scorers.py`, add an instance to `MultiAxisScorer.scorers`.
- **New failure taxonomy?** Swap `HeuristicMastClassifier` for your own classifier implementing `.classify(case) -> Enum`.

## Roadmap

- CrewAI + MS Agent Framework adapters
- LLM-as-judge MAST classifier (replacing v0 heuristic)
- GitHub Actions PR-comment integration for regression deltas

## License

MIT — use it, fork it, cite it.
