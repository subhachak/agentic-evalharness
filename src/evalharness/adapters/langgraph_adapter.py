"""
LangGraph adapter.

Expects raw_records shaped like a simplified LangGraph run export:

{
  "case_id": "case_001",
  "category": "intent_routing",
  "input": "Cancel my subscription",
  "expected_label": "positive",
  "actual_label": "positive",
  "latency_ms": 842.0,
  "cost_usd": 0.0031,
  "node_trace": [
     {"node": "router", "action": "classify_intent", "tool_calls": [], "output": "cancel_intent"},
     {"node": "cancel_agent", "action": "confirm_cancellation", "tool_calls": ["crm.lookup"], "output": "confirmed"}
  ]
}

This mirrors what you'd realistically pull from a LangGraph checkpoint/state
history — node name instead of a generic "agent_role", but semantically the
same thing.
"""
from __future__ import annotations

from typing import Any

from ..schema import AgentStep, EvalCase
from .base import FrameworkAdapter


class LangGraphAdapter(FrameworkAdapter):
    framework_name = "langgraph"

    def adapt(self, raw_records: list[dict[str, Any]]) -> list[EvalCase]:
        cases: list[EvalCase] = []
        for rec in raw_records:
            steps = [
                AgentStep(
                    agent_role=node.get("node", "unknown_node"),
                    action=node.get("action", ""),
                    tool_calls=node.get("tool_calls", []),
                    output=node.get("output"),
                )
                for node in rec.get("node_trace", [])
            ]
            cases.append(EvalCase(
                case_id=rec["case_id"],
                category=rec.get("category", "uncategorized"),
                input=rec["input"],
                expected_label=rec["expected_label"],
                actual_label=rec["actual_label"],
                latency_ms=rec.get("latency_ms", 0.0),
                cost_usd=rec.get("cost_usd", 0.0),
                framework=self.framework_name,
                steps=steps,
                metadata=rec.get("metadata", {}),
            ))
        return cases
