# Agentic Eval Harness

Regression-gating infrastructure for **GitHub Copilot agents** — the coding agent that
works issues into PRs, and the custom Copilot Extensions/skillset agents teams build on
top of Copilot Chat. Repeatable, CI-integrated scoring, MAST-taxonomy failure
classification, and regression detection, so "did the agent get worse this sprint?" has
an actual answer instead of a vibe.

## Why this exists

Clients rolling out Copilot's coding agent across their repos, or shipping their own
Copilot Extension, hit the same wall: there's no standardized way to prove the agent
isn't quietly regressing as prompts, skillset functions, or repo instructions change.
This harness treats evaluation as first-class infrastructure, the way unit testing is
for traditional software: pluggable, config-driven, and CI-native from day one.

## Quickstart

```bash
pip install -e .
evalharness run --trace examples/sample_trace_ghcp_coding_agent.json --config examples/config.yaml
```

Exit code `0` = gate passed. Exit code `1` = gate failed (CI-friendly).

For a custom Copilot Extension / skillset agent instead of the coding agent:

```bash
evalharness run --trace examples/sample_trace_ghcp_extension.json --config examples/config.yaml --framework ghcp_extension
```

## What v0.1 includes

- **GitHub Copilot coding agent adapter**: normalizes a Copilot coding-agent session
  (issue → steps → PR) into a unified `EvalCase` schema — *provisional*, built from
  public docs on the session model rather than a real client export; validate field
  names against an actual session/Actions log before trusting it for a production gate
- **GitHub Copilot Extension adapter**: same, for custom agents built on the Copilot
  Extensibility API (skillset function calls, references, confirmations) — also
  *provisional*, same caveat
- **LangGraph adapter**: included for teams running a mixed stack (Copilot agents plus
  an in-house LangGraph agent) — same `EvalCase` schema, same gate
- **Multi-axis scorer**: precision, recall, false-positive count, latency, cost — each
  independently pluggable
- **Canary category breakdown**: per-category scoring, the source data for a
  failure-mode heatmap
- **YAML threshold gates**: pass/fail criteria as config, not code
- **MAST failure classification (v0 heuristic)**: maps failing cases to the 14 MAST
  failure modes; swap in an LLM-judge behind the same interface for v1
- **SQLite run history + regression diffing**: every run persisted with git SHA, diffed
  against the prior run

## Architecture

```
Raw trace → Framework Adapter → Unified EvalCase schema
    → Multi-Axis Scorer → Threshold Gate → Pass/Fail
    → MAST Classifier → Failure mode heatmap
    → Run History (SQLite) → Regression diff vs. last run
```

Core engine never imports a framework-specific library — only adapters do. Adding a new
framework (or validating the GHCP adapters against a real session export) means
implementing or adjusting `FrameworkAdapter.adapt()`; nothing else changes.

## Extending it

- **Validating the GHCP adapters?** Grab a real session export (coding agent: the PR's
  session log / backing Actions run; Extension: your server's request/response logs),
  compare it to the docstring in
  [`adapters/ghcp_coding_agent.py`](src/evalharness/adapters/ghcp_coding_agent.py) or
  [`adapters/ghcp_extension.py`](src/evalharness/adapters/ghcp_extension.py), and adjust
  `adapt()` to match.
- **New framework?** Subclass `evalharness.adapters.base.FrameworkAdapter`, register it
  in `cli.py`'s `ADAPTERS` dict.
- **New scoring axis?** Implement the `Scorer` protocol in `scorers.py`, add an instance
  to `MultiAxisScorer.scorers`.
- **New failure taxonomy?** Swap `HeuristicMastClassifier` for your own classifier
  implementing `.classify(case) -> Enum`.

## Roadmap

- Validate both GHCP adapters against real client session/log exports, replacing the
  provisional field mapping with a confirmed one
- GitHub Actions check-run integration: post the gate result as an inline PR check on
  the coding agent's own PR
- LLM-as-judge MAST classifier (replacing v0 heuristic)
- CrewAI + MS Agent Framework adapters (secondary — for mixed-stack clients)

## License

MIT — use it, fork it, cite it.
