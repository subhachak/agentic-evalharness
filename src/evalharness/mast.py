"""
MAST failure mode classification.

MAST (Multi-Agent System failure Taxonomy) defines 14 failure modes across
three categories: specification issues, inter-agent misalignment, and task
verification failures. This module maps failing EvalCases to those modes.

v0 (this file): heuristic/rule-based classifier — fast, free, no external
calls, good enough to prove the pattern and ship v0.1.
v1 (roadmap): swap in an LLM-as-judge classifier behind the same interface
(`classify(case) -> MastMode`) with no changes required elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .schema import EvalCase


class MastMode(str, Enum):
    # Specification issues
    TASK_SPEC_AMBIGUITY = "task_specification_ambiguity"
    ROLE_SPEC_AMBIGUITY = "role_specification_ambiguity"
    STEP_REPETITION = "step_repetition"
    # Inter-agent misalignment
    ROLE_CONFUSION = "role_confusion"
    CONVERSATION_RESET = "conversation_reset"
    INFORMATION_WITHHOLDING = "information_withholding"
    IGNORED_INPUT = "ignored_other_agent_input"
    REASONING_ACTION_MISMATCH = "reasoning_action_mismatch"
    # Task verification failures
    PREMATURE_TERMINATION = "premature_termination"
    NO_VERIFICATION = "no_or_incomplete_verification"
    INCORRECT_VERIFICATION = "incorrect_verification"
    UNCLASSIFIED = "unclassified"


@dataclass
class HeuristicMastClassifier:
    """
    Naive keyword/structure-based classifier over AgentStep traces.
    Intended as a placeholder that demonstrates the interface — not a
    production-grade classifier. Real deployments should replace this
    with an LLM-judge implementing the same `classify` method.
    """

    def classify(self, case: EvalCase) -> MastMode:
        if case.is_correct:
            return MastMode.UNCLASSIFIED  # nothing to classify — not a failure

        if not case.steps:
            return MastMode.NO_VERIFICATION

        roles = [s.agent_role for s in case.steps]
        actions = [s.action.lower() for s in case.steps]

        if len(case.steps) == 1:
            return MastMode.PREMATURE_TERMINATION

        if len(set(actions)) == 1 and len(actions) > 2:
            return MastMode.STEP_REPETITION

        if len(set(roles)) == 1 and len(roles) > 1:
            return MastMode.ROLE_CONFUSION

        if any("verify" in a or "check" in a for a in actions):
            return MastMode.INCORRECT_VERIFICATION

        return MastMode.NO_VERIFICATION

    def classify_run(self, cases: list[EvalCase]) -> dict[str, MastMode]:
        return {c.case_id: self.classify(c) for c in cases if not c.is_correct}
