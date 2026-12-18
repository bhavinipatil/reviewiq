"""Prometheus metrics for the API. Served at GET /metrics/prometheus (the JSON summary stays at /metrics).

Each app gets its own registry, so tests can create many apps without "duplicated timeseries" errors.
Alert ideas (see deploy/prometheus/alerts.yml): p95 latency, ungrounded answers > 0, fallback rate,
cache/vector-DB errors.
"""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


class ApiMetrics:
    def __init__(self, agent):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("reviewqa_requests_total", "Questions answered", ["route", "cache_hit", "outcome"], registry=r)
        self.latency = Histogram("reviewqa_request_latency_seconds", "End-to-end /ask latency", ["cache_hit"],
                                 buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5), registry=r)
        self.cost = Counter("reviewqa_llm_cost_usd_total", "LLM spend", registry=r)
        self.baseline = Counter("reviewqa_llm_baseline_cost_usd_total", "Spend if every question used the large model", registry=r)
        self.fallback = Counter("reviewqa_llm_fallback_total", "Answers that needed a fallback provider", registry=r)
        self.ungrounded = Counter("reviewqa_ungrounded_total", "Answers whose quotes failed verification", registry=r)
        self.errors = Counter("reviewqa_http_errors_total", "Failed requests", ["status"], registry=r)
        g = Gauge("reviewqa_cache_errors", "Cache backend errors since start (e.g. Redis down)", registry=r)
        g.set_function(lambda: float(getattr(agent.cache, "errors", 0)) if agent.cache is not None else 0.0)
        g = Gauge("reviewqa_vector_db_errors", "Vector DB errors since start (served from memory instead)", registry=r)
        g.set_function(lambda: float(getattr(agent.corpus.review_index, "dense_errors", 0)))
        g = Gauge("reviewqa_cache_hit_rate", "Semantic cache hit rate since start", registry=r)
        g.set_function(lambda: float(agent.cache.hit_rate) if agent.cache is not None else 0.0)
        g = Gauge("reviewqa_index_reviews", "Reviews in the loaded index", registry=r)
        g.set_function(lambda: float(len(agent.corpus.reviews)))

    def observe(self, ans) -> None:
        outcome = ("clarify" if ans.needs_clarification else "abstained" if ans.abstained else "answered")
        hit = str(bool(ans.cache_hit)).lower()
        self.requests.labels(ans.route or "none", hit, outcome).inc()
        self.latency.labels(hit).observe(ans.latency_ms / 1000.0)
        self.cost.inc(ans.cost or 0.0)
        self.baseline.inc(ans.baseline_cost or 0.0)
        if ans.fallback_used:
            self.fallback.inc()
        if not ans.grounded:
            self.ungrounded.inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
