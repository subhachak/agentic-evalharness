"""
Unified schema for the Agentic Eval Harness.

Every framework adapter (LangGraph, CrewAI, MS Agent Framework, ...) normalizes
its native trace format into these two models. Nothing downstream (scorers,
gate evaluator, MAST classifier, storage) ever needs to know which framework
produced the run.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


class AgentStep(BaseModel):
    """A single step inside an agent's execution trace."""

    agent_role: str
    action: str
    tool_calls: list[str] = Field(default_factory=list)
    output: Optional[str] = None
    timestamp: Optional[datetime] = None


class EvalCase(BaseModel):
    """
    One scoreable unit of work: a single task run through the agent system,
    with a known expected outcome (ground truth) and the actual outcome.

    This is intentionally classification-shaped (expected_label / actual_label)
    because the harness's primary use case — inherited from real eval work on
    routing/classification agents — is precision/recall/false-positive gating.
    Free-text/generative tasks can still be scored by treating expected_label
    as a category (e.g. "correct" / "incorrect") assigned by an upstream judge.
    """

    case_id: str
    category: str = "uncategorized"          # canary category tag
    input: str
    expected_label: str
    actual_label: str
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    framework: str = "unknown"
    steps: list[AgentStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_correct(self) -> bool:
        return self.expected_label == self.actual_label


class EvalRun(BaseModel):
    """A full evaluation run: a batch of EvalCases plus run-level provenance."""

    run_id: str
    git_sha: Optional[str] = None
    config_version: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cases: list[EvalCase] = Field(default_factory=list)
