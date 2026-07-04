"""
Threshold gate evaluator.

Reads pass/fail criteria from a YAML config so gates can change without
touching code — e.g. tightening precision from 0.90 to 0.95 as a system
matures is a config diff, not a code review.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GateResult:
    passed: bool
    failures: list[str]
    scores: dict[str, float]


@dataclass
class ThresholdGate:
    config: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ThresholdGate":
        with open(path) as f:
            return cls(config=yaml.safe_load(f) or {})

    def evaluate(self, scores: dict[str, float]) -> GateResult:
        failures: list[str] = []

        for metric, rule in self.config.get("min_thresholds", {}).items():
            actual = scores.get(metric)
            if actual is None:
                failures.append(f"metric '{metric}' not found in scores")
                continue
            if actual < rule:
                failures.append(f"{metric}={actual:.4f} below minimum {rule}")

        for metric, rule in self.config.get("max_thresholds", {}).items():
            actual = scores.get(metric)
            if actual is None:
                failures.append(f"metric '{metric}' not found in scores")
                continue
            if actual > rule:
                failures.append(f"{metric}={actual:.4f} above maximum {rule}")

        return GateResult(passed=len(failures) == 0, failures=failures, scores=scores)
