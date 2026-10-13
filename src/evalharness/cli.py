from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .adapters.ghcp_coding_agent import GHCPCodingAgentAdapter
from .adapters.ghcp_extension import GHCPExtensionAdapter
from .adapters.langgraph_adapter import LangGraphAdapter
from .gate import ThresholdGate
from .mast import HeuristicMastClassifier
from .schema import EvalRun
from .scorers import MultiAxisScorer
from .storage import RunHistoryStore

app = typer.Typer(
    help="Agentic Eval Harness — regression-gating infrastructure for GitHub Copilot agents.",
    no_args_is_help=True,
)
console = Console()

ADAPTERS = {
    "ghcp_coding_agent": GHCPCodingAgentAdapter,
    "ghcp_extension": GHCPExtensionAdapter,
    "langgraph": LangGraphAdapter,
}


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


@app.command()
def run(
    trace: Path = typer.Option(..., help="Path to raw trace JSON file (list of framework-native records)"),
    config: Path = typer.Option(..., help="Path to gate config YAML"),
    framework: str = typer.Option("ghcp_coding_agent", help="Framework adapter to use"),
    db: Path = typer.Option("evalharness_runs.db", help="Path to SQLite run history DB"),
):
    """Run a full eval: adapt -> score -> classify -> gate -> persist -> report."""
    if framework not in ADAPTERS:
        console.print(f"[red]Unknown framework '{framework}'. Available: {list(ADAPTERS)}[/red]")
        raise typer.Exit(code=2)

    raw_records = json.loads(trace.read_text())
    adapter = ADAPTERS[framework]()
    cases = adapter.adapt(raw_records)

    run_id = f"run-{uuid.uuid4().hex[:8]}"
    eval_run = EvalRun(run_id=run_id, git_sha=_git_sha())
    eval_run.cases = cases

    scorer = MultiAxisScorer()
    scores = scorer.score_all(eval_run)
    by_category = scorer.score_by_category(eval_run)

    classifier = HeuristicMastClassifier()
    failures = classifier.classify_run(cases)

    gate = ThresholdGate.from_yaml(config)
    result = gate.evaluate(scores)

    store = RunHistoryStore(db)
    deltas = store.diff_against_latest(run_id, scores)
    store.save_run(run_id, scores, result.passed, git_sha=eval_run.git_sha,
                    created_at=eval_run.created_at.isoformat())

    _print_report(run_id, scores, by_category, failures, result, deltas)

    if not result.passed:
        raise typer.Exit(code=1)


def _print_report(run_id, scores, by_category, failures, gate_result, deltas):
    console.print(f"\n[bold]Eval Run:[/bold] {run_id}\n")

    table = Table(title="Overall Scores")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Δ vs last run", justify="right")
    for metric, val in scores.items():
        delta_str = ""
        if metric in deltas:
            d = deltas[metric]["delta"]
            color = "green" if d >= 0 else "red"
            delta_str = f"[{color}]{d:+.4f}[/{color}]"
        table.add_row(metric, f"{val:.4f}", delta_str)
    console.print(table)

    cat_table = Table(title="Scores by Canary Category (heatmap source)")
    cat_table.add_column("Category")
    for metric in scores:
        cat_table.add_column(metric, justify="right")
    for cat, cat_scores in by_category.items():
        cat_table.add_row(cat, *[f"{cat_scores[m]:.3f}" for m in scores])
    console.print(cat_table)

    if failures:
        fail_table = Table(title="MAST Failure Classification")
        fail_table.add_column("Case ID")
        fail_table.add_column("MAST Mode")
        for case_id, mode in failures.items():
            fail_table.add_row(case_id, mode.value)
        console.print(fail_table)

    if gate_result.passed:
        console.print("\n[bold green]GATE: PASSED[/bold green]\n")
    else:
        console.print("\n[bold red]GATE: FAILED[/bold red]")
        for f in gate_result.failures:
            console.print(f"  - {f}")
        console.print()


@app.command()
def version():
    """Print the evalharness version."""
    console.print("agentic-evalharness v0.1.0")


if __name__ == "__main__":
    app()
