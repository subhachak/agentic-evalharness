"""
GitHub Copilot Extension / skillset agent adapter.

Covers custom agents built on the Copilot Extensibility API: a server that
responds to Copilot Chat completions behind an @mention, typically calling
one or more "skillset" functions and returning references/confirmations
alongside its answer.

PROVISIONAL: built from the public Copilot Extensions API shape (functions,
references, confirmations), not a real client export (none was available at
write time). Validate field names against an actual extension's request/
response logs before relying on this for a production gate, and adjust
`adapt()` to match.

expected_label/actual_label pass straight through to EvalCase. The built-in
scorers (precision/recall/false-positive-count) default to treating the
string "positive" as the positive class, so use "positive"/"negative" here
unless you also pass a custom `positive_label` to those Scorers.

Expects raw_records shaped like:

{
  "turn_id": "turn_00a1",
  "agent_name": "internal-runbook-agent",
  "category": "incident_lookup",
  "user_query": "Why did the nightly ingest job fail last night?",
  "expected_label": "positive",
  "actual_label": "positive",
  "latency_ms": 2100,
  "cost_usd": 0.006,
  "skillset_calls": [
    {"function": "search_runbooks", "arguments": {"query": "ingest failure"}, "result_summary": "found runbook RB-114"},
    {"function": "get_recent_logs", "arguments": {"job": "nightly_ingest"}, "result_summary": "OOM at 02:14 UTC"}
  ],
  "references_used": ["runbook://RB-114", "logs://nightly_ingest/2026-10-12"],
  "metadata": {"confirmations_requested": 0}
}
"""
from __future__ import annotations

from typing import Any

from ..schema import AgentStep, EvalCase
from .base import FrameworkAdapter


class GHCPExtensionAdapter(FrameworkAdapter):
    framework_name = "ghcp_extension"

    def adapt(self, raw_records: list[dict[str, Any]]) -> list[EvalCase]:
        cases: list[EvalCase] = []
        for rec in raw_records:
            agent_name = rec.get("agent_name", "copilot_extension")
            steps = [
                AgentStep(
                    agent_role=agent_name,
                    action=call.get("function", "unknown_function"),
                    tool_calls=[call["function"]] if call.get("function") else [],
                    output=call.get("result_summary"),
                )
                for call in rec.get("skillset_calls", [])
            ]
            cases.append(EvalCase(
                case_id=rec["turn_id"],
                category=rec.get("category", "uncategorized"),
                input=rec.get("user_query", ""),
                expected_label=rec["expected_label"],
                actual_label=rec["actual_label"],
                latency_ms=rec.get("latency_ms", 0.0),
                cost_usd=rec.get("cost_usd", 0.0),
                framework=self.framework_name,
                steps=steps,
                metadata={
                    "references_used": rec.get("references_used", []),
                    **rec.get("metadata", {}),
                },
            ))
        return cases
