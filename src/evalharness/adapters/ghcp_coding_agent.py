"""
GitHub Copilot coding agent adapter.

Covers the autonomous "assign an issue to Copilot" agent: it runs in a
firewalled GitHub Actions-backed ephemeral environment, works a session
(reading files, running commands, editing code, running tests), and opens
a pull request. GitHub exposes this as a session timeline on the PR plus
the backing Actions workflow run.

PROVISIONAL: built from public GitHub docs on the coding agent's session
model, not a real client export (none was available at write time). The
step/tool-call vocabulary below (read_file, bash, str_replace_editor,
github_pr_push, ...) is a reasonable approximation of what a session log
contains, not a guaranteed schema. Validate field names against an actual
exported session (or Actions job log) from a client repo before relying on
this for a production gate, and adjust `adapt()` to match.

expected_outcome/actual_outcome feed straight into EvalCase.expected_label/actual_label.
The built-in scorers (precision/recall/false-positive-count) default to treating the
string "positive" as the positive class, so use "positive"/"negative" here unless you
also pass a custom `positive_label` to those Scorers.

Expects raw_records shaped like:

{
  "session_id": "copilot-session-a1b2c3",
  "issue_number": 482,
  "issue_title": "Fix off-by-one in pagination",
  "category": "bug_fix",
  "expected_outcome": "positive",
  "actual_outcome": "positive",
  "latency_ms": 184000,
  "cost_usd": 0.42,
  "steps": [
    {"tool": "read_file", "path": "src/pagination.py", "summary": "located page_size usage"},
    {"tool": "str_replace_editor", "path": "src/pagination.py", "summary": "fixed boundary condition"},
    {"tool": "bash", "command": "pytest tests/test_pagination.py", "summary": "tests passed"},
    {"tool": "github_pr_push", "summary": "pushed commit, opened PR #491"}
  ],
  "ci_checks_passed": true,
  "metadata": {"pr_number": 491}
}
"""
from __future__ import annotations

from typing import Any

from ..schema import AgentStep, EvalCase
from .base import FrameworkAdapter


class GHCPCodingAgentAdapter(FrameworkAdapter):
    framework_name = "ghcp_coding_agent"

    def adapt(self, raw_records: list[dict[str, Any]]) -> list[EvalCase]:
        cases: list[EvalCase] = []
        for rec in raw_records:
            steps = [
                AgentStep(
                    agent_role="copilot_coding_agent",
                    action=step.get("tool", "unknown_tool"),
                    tool_calls=[step["tool"]] if step.get("tool") else [],
                    output=step.get("summary") or step.get("command"),
                )
                for step in rec.get("steps", [])
            ]
            cases.append(EvalCase(
                case_id=rec["session_id"],
                category=rec.get("category", "uncategorized"),
                input=rec.get("issue_title", ""),
                expected_label=rec["expected_outcome"],
                actual_label=rec["actual_outcome"],
                latency_ms=rec.get("latency_ms", 0.0),
                cost_usd=rec.get("cost_usd", 0.0),
                framework=self.framework_name,
                steps=steps,
                metadata={
                    "issue_number": rec.get("issue_number"),
                    "ci_checks_passed": rec.get("ci_checks_passed"),
                    **rec.get("metadata", {}),
                },
            ))
        return cases
