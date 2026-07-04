"""
Run history storage.

SQLite, zero-infra by design (Section 5, design principles): no external DB
dependency required to get regression detection working locally or in CI.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    git_sha TEXT,
    config_version TEXT,
    created_at TEXT,
    scores_json TEXT,
    passed INTEGER
);
"""


class RunHistoryStore:
    def __init__(self, db_path: str | Path = "evalharness_runs.db"):
        self.db_path = str(db_path)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(SCHEMA)

    def save_run(
        self,
        run_id: str,
        scores: dict[str, float],
        passed: bool,
        git_sha: Optional[str] = None,
        config_version: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, git_sha, config_version, created_at,
                 json.dumps(scores), int(passed)),
            )

    def latest_run(self, exclude_run_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT * FROM runs"
            params: tuple = ()
            if exclude_run_id:
                query += " WHERE run_id != ?"
                params = (exclude_run_id,)
            query += " ORDER BY created_at DESC LIMIT 1"
            row = conn.execute(query, params).fetchone()
            return dict(row) if row else None

    def diff_against_latest(self, run_id: str, scores: dict[str, float]) -> dict[str, dict[str, float]]:
        """Compare `scores` against the most recent prior run. Returns per-metric deltas."""
        prior = self.latest_run(exclude_run_id=run_id)
        if not prior:
            return {}
        prior_scores = json.loads(prior["scores_json"])
        deltas = {}
        for metric, val in scores.items():
            prior_val = prior_scores.get(metric)
            if prior_val is not None:
                deltas[metric] = {"prior": prior_val, "current": val, "delta": val - prior_val}
        return deltas
