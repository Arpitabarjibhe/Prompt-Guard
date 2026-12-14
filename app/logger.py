"""SQLite telemetry logger (stores text hashes by default, never raw text)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class FirewallLogger:
    """Writes firewall check events to SQLite and computes summary stats."""

    def __init__(self, db_path: Path | str, store_raw_text: bool = False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_raw_text = bool(store_raw_text)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS check_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    source TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    score REAL NOT NULL,
                    layer TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    raw_text TEXT
                )
                """
            )
            conn.commit()

    def log(
        self,
        *,
        text_hash: str,
        source: str,
        decision: str,
        score: float,
        layer: str,
        reason: str,
        latency_ms: float,
        cost_usd: float,
        raw_text: str | None = None,
    ) -> None:
        """Persist a single check record."""
        created_at = datetime.now(timezone.utc).isoformat()
        stored_raw = raw_text if self.store_raw_text else None
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO check_logs (
                    created_at, text_hash, source, decision, score, layer,
                    reason, latency_ms, cost_usd, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    text_hash,
                    source,
                    decision,
                    float(score),
                    layer,
                    reason,
                    float(latency_ms),
                    float(cost_usd),
                    stored_raw,
                ),
            )
            conn.commit()

    def get_stats(self) -> dict[str, Any]:
        """Compute aggregate counts, latency percentiles, and estimated cost."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT decision, layer, latency_ms, cost_usd FROM check_logs"
            ).fetchall()

        total = len(rows)
        decisions = {"allow": 0, "flag": 0, "block": 0}
        layers = {"cache": 0, "rules": 0, "classifier": 0, "judge": 0}
        latencies: list[float] = []
        total_cost = 0.0

        for r in rows:
            dec = r["decision"]
            decisions[dec] = decisions.get(dec, 0) + 1
            lay = r["layer"]
            layers[lay] = layers.get(lay, 0) + 1
            latencies.append(float(r["latency_ms"]))
            total_cost += float(r["cost_usd"])

        judge_calls = layers.get("judge", 0)
        return {
            "total_checks": total,
            "decisions": decisions,
            "layers": layers,
            "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
            "p50_latency_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
            "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "judge_calls": judge_calls,
            "judge_call_rate_pct": (judge_calls / total * 100.0) if total > 0 else 0.0,
            "total_cost_usd": total_cost,
            "cost_per_1k_usd": (total_cost / total * 1000.0) if total > 0 else 0.0,
        }

    def get_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent check log entries (newest first) without raw text."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, text_hash, source, decision, score, layer,
                       reason, latency_ms, cost_usd
                FROM check_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
