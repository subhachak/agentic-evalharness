"""
Adapter interface.

A framework adapter's only job is turning that framework's native run/trace
format into a list of EvalCase objects. The core engine (scorers, gate,
MAST classifier, storage) never imports a framework-specific library —
only adapters do. This is what keeps the harness framework-agnostic.

To add support for a new framework: subclass FrameworkAdapter and implement
`adapt`. Nothing else in the codebase needs to change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..schema import EvalCase


class FrameworkAdapter(ABC):
    framework_name: str = "unknown"

    @abstractmethod
    def adapt(self, raw_records: list[dict[str, Any]]) -> list[EvalCase]:
        """Convert framework-native records into unified EvalCase objects."""
        raise NotImplementedError
