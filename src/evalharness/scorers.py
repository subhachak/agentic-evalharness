"""
Multi-axis scoring engine.

Each axis is an independent, pluggable Scorer. New axes are added by
implementing the Scorer protocol and registering an instance — no changes
to the core engine required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .schema import EvalRun


class Scorer(Protocol):
    name: str

    def score(self, run: EvalRun) -> float:
        ...


@dataclass
class PrecisionScorer:
    """Of all cases the agent labeled positive, what fraction were correct."""

    positive_label: str = "positive"
    name: str = "precision"

    def score(self, run: EvalRun) -> float:
        predicted_positive = [c for c in run.cases if c.actual_label == self.positive_label]
        if not predicted_positive:
            return 1.0  # vacuously true — no positives predicted, none wrong
        true_positive = [c for c in predicted_positive if c.expected_label == self.positive_label]
        return len(true_positive) / len(predicted_positive)


@dataclass
class RecallScorer:
    """Of all cases that should have been positive, what fraction were caught."""

    positive_label: str = "positive"
    name: str = "recall"

    def score(self, run: EvalRun) -> float:
        actual_positive = [c for c in run.cases if c.expected_label == self.positive_label]
        if not actual_positive:
            return 1.0
        caught = [c for c in actual_positive if c.actual_label == self.positive_label]
        return len(caught) / len(actual_positive)


@dataclass
class FalsePositiveCountScorer:
    """Absolute count of false positives — used for hard 0-FP gates."""

    positive_label: str = "positive"
    name: str = "false_positive_count"

    def score(self, run: EvalRun) -> float:
        return float(sum(
            1 for c in run.cases
            if c.actual_label == self.positive_label and c.expected_label != self.positive_label
        ))


@dataclass
class LatencyScorer:
    name: str = "avg_latency_ms"

    def score(self, run: EvalRun) -> float:
        if not run.cases:
            return 0.0
        return sum(c.latency_ms for c in run.cases) / len(run.cases)


@dataclass
class CostScorer:
    name: str = "total_cost_usd"

    def score(self, run: EvalRun) -> float:
        return sum(c.cost_usd for c in run.cases)


@dataclass
class MultiAxisScorer:
    """Runs a registered set of Scorers over an EvalRun and returns all results."""

    scorers: list[Scorer] = field(default_factory=lambda: [
        PrecisionScorer(),
        RecallScorer(),
        FalsePositiveCountScorer(),
        LatencyScorer(),
        CostScorer(),
    ])

    def score_all(self, run: EvalRun) -> dict[str, float]:
        return {s.name: s.score(run) for s in self.scorers}

    def score_by_category(self, run: EvalRun) -> dict[str, dict[str, float]]:
        """Same scoring, broken out per canary category — powers the heatmap."""
        categories = sorted({c.category for c in run.cases})
        results: dict[str, dict[str, float]] = {}
        for cat in categories:
            sub_run = EvalRun(
                run_id=f"{run.run_id}::{cat}",
                cases=[c for c in run.cases if c.category == cat],
            )
            results[cat] = self.score_all(sub_run)
        return results
