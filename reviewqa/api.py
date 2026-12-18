"""FastAPI service.  Run:  python -m reviewqa serve --index index\\index.pkl"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from .agent import ProductQAAgent
from .app import agent_from_env


class AskRequest(BaseModel):
    question: str
    asin: Optional[str] = None
    use_cache: bool = True
    session_id: Optional[str] = None      # send the same id on each turn to allow follow-up questions


class DecideRequest(BaseModel):
    needs: str                         # e.g. "quiet, easy to install, price matters most"
    asin: Optional[str] = None         # one product: it is compared with the most similar ones
    asins: Optional[List[str]] = None  # or the exact products to choose between
    k: int = 3


class CompareRequest(BaseModel):
    asins: List[str]
    question: str = ""


def create_app(agent: Optional[ProductQAAgent] = None) -> FastAPI:
    agent = agent or agent_from_env()
    lock = threading.Lock()          # the cache and index are shared; keep the demo service simple and safe
    app = FastAPI(title="ReviewIQ", version="0.2.0")
    log = logging.getLogger("reviewqa.api")
    try:
        from .monitoring import CONTENT_TYPE, ApiMetrics
        prom = ApiMetrics(agent)
    except ImportError:                      # prometheus_client not installed: API still works
        prom = None

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        try:
            resp = await call_next(request)
        except Exception:
            if prom:
                prom.errors.labels("500").inc()
            log.exception(json.dumps({"request_id": rid, "path": request.url.path, "status": 500}))
            raise
        if prom and resp.status_code >= 400:
            prom.errors.labels(str(resp.status_code)).inc()
        resp.headers["x-request-id"] = rid
        log.info(json.dumps({"request_id": rid, "path": request.url.path, "status": resp.status_code,
                             "ms": round(1000 * (time.perf_counter() - t0), 1)}))
        return resp

    @app.get("/health")
    def health():
        return {"status": "ok", "cache_backend": getattr(agent.cache, "backend", type(agent.cache).__name__),
                "vector_store": getattr(agent.corpus.review_index.dense, "name", "numpy"), "products": len(agent.corpus.products), "reviews": len(agent.corpus.reviews),
                "corpus_version": agent.corpus.version, "embedder": agent.corpus.embedder.name}

    @app.get("/products")
    def products(q: str = "", limit: int = 20):
        items = agent.corpus.suggest_products(q, k=limit) if q else list(agent.corpus.products.values())[:limit]
        return [{"asin": p.asin, "title": p.title, "price": p.price} for p in items]

    @app.post("/ask")
    def ask(req: AskRequest):
        if not req.question.strip():
            raise HTTPException(400, "question is empty")
        with lock:
            ans = agent.ask(req.question, req.asin, req.use_cache, session_id=req.session_id)
        if prom:
            prom.observe(ans)
        return ans.to_dict()

    @app.post("/compare")
    def compare(req: CompareRequest):
        if len(set(req.asins)) < 2:
            raise HTTPException(400, "give at least two different product ids")
        with lock:
            ans = agent.compare(req.question, req.asins)
        if ans.needs_clarification:
            raise HTTPException(404, ans.text)
        if prom:
            prom.observe(ans)
        return ans.to_dict()

    @app.post("/decide")
    def decide(req: DecideRequest):
        if not (req.asin or req.asins):
            raise HTTPException(400, "give a product id (asin) or a list of product ids (asins)")
        if req.asins and len(set(req.asins)) > 5:
            raise HTTPException(400, "choose between at most 5 products")
        if len(req.needs) > 1000:
            raise HTTPException(400, "needs text is too long (max 1000 characters)")
        with lock:
            d = agent.decide(req.needs, req.asin, req.asins, max(2, min(req.k, 5)))
        return d.to_dict()

    @app.get("/metrics/prometheus")
    def prometheus():
        if prom is None:
            raise HTTPException(501, "install prometheus-client")
        return Response(prom.render(), media_type=CONTENT_TYPE)

    @app.get("/metrics")
    def metrics():
        return agent.metrics.summary() if agent.metrics else {}

    @app.get("/metrics/recent")
    def recent(limit: int = 50):
        return agent.metrics.rows(limit) if agent.metrics else []

    @app.post("/cache/invalidate")
    def invalidate(asin: Optional[str] = None):
        return {"removed": agent.cache.invalidate(asin) if agent.cache is not None else 0}

    return app
