from __future__ import annotations

import sqlite3
import threading
import time
from typing import Dict, List

import numpy as np

_COLS = ["ts", "asin", "question", "route", "cache_hit", "latency_ms", "cost", "baseline_cost", "in_tokens",
         "out_tokens", "provider", "model", "fallback", "grounded", "abstained", "n_aspects"]


class MetricsLog:
    """One row per question. `baseline_cost` = what the same question would have cost with the large
    model and no cache, so savings are measured against a fixed reference."""

    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute("create table if not exists requests (ts REAL, asin TEXT, question TEXT, route TEXT, "
                          "cache_hit INTEGER, latency_ms REAL, cost REAL, baseline_cost REAL, in_tokens INTEGER, "
                          "out_tokens INTEGER, provider TEXT, model TEXT, fallback INTEGER, grounded INTEGER, "
                          "abstained INTEGER, n_aspects INTEGER)")
        self.conn.commit()

    def log(self, **kw) -> None:
        row = {c: kw.get(c) for c in _COLS}
        row["ts"] = row["ts"] or time.time()
        with self.lock:
            self.conn.execute(f"insert into requests values ({','.join('?' * len(_COLS))})",
                              [int(v) if isinstance(v, bool) else v for v in (row[c] for c in _COLS)])
            self.conn.commit()

    def rows(self, limit: int = 200) -> List[dict]:
        with self.lock:
            cur = self.conn.execute("select * from requests order by ts desc limit ?", (limit,))
            return [dict(zip(_COLS, r)) for r in cur.fetchall()]

    def summary(self) -> Dict[str, float]:
        with self.lock:
            cur = self.conn.execute("select * from requests")
            data = [dict(zip(_COLS, r)) for r in cur.fetchall()]
        n = len(data)
        if not n:
            return {"requests": 0}
        lat = np.array([d["latency_ms"] for d in data], dtype=float)
        cost = sum(d["cost"] or 0 for d in data)
        base = sum(d["baseline_cost"] or 0 for d in data)
        hits = sum(1 for d in data if d["cache_hit"])
        routes = {}
        for d in data:
            if not d["cache_hit"] and d["route"]:
                routes[d["route"]] = routes.get(d["route"], 0) + 1
        return {
            "requests": n,
            "cache_hit_rate": round(hits / n, 4),
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            "total_cost": round(cost, 6),
            "baseline_cost": round(base, 6),
            "savings_pct": round(100 * (base - cost) / base, 2) if base > 0 else 0.0,
            "cost_per_1k_questions": round(1000 * cost / n, 4),
            "fallback_rate": round(sum(1 for d in data if d["fallback"]) / n, 4),
            "abstain_rate": round(sum(1 for d in data if d["abstained"]) / n, 4),
            "grounded_rate": round(sum(1 for d in data if d["grounded"]) / n, 4),
            "route_mix": routes,
        }
