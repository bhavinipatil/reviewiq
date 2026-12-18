"""Wiring: build a ready-to-use agent from a saved index (or from synthetic demo data)."""
from __future__ import annotations

import os
from typing import Optional

from .agent import ProductQAAgent
import logging

from .cache import FailSafeCache, RedisSemanticCache, SemanticCache
from .config import Config
from .corpus import Corpus
from .embeddings import get_embedder
from .llm import build_tiers
from .metrics import MetricsLog
from .synth import make_synthetic


def _retry(fn, tries: int, wait_s: float = 2.0):
    """Services in docker-compose may start a few seconds after the API: try a few times before falling back."""
    import time
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait_s)


def build_agent(index_path: Optional[str] = None, embedder_spec: str = "hash", offline_llm: Optional[bool] = None,
                metrics_path: str = ":memory:", cfg: Optional[Config] = None, with_cache: bool = True,
                with_llm: bool = True, qdrant: Optional[str] = None, redis_url: Optional[str] = None,
                connect_tries: int = 1) -> ProductQAAgent:
    """qdrant: Qdrant URL / folder / ":memory:" for the review vectors (default: in-memory numpy).
    redis_url: redis://host:6379/0 for a shared semantic cache (default: in-process cache).
    Both fall back to the in-process version if the service can't be reached."""
    cfg = cfg or Config()
    if index_path and os.path.exists(index_path):
        corpus = Corpus.load(index_path)
        spec = os.environ.get("REVIEWQA_QUESTION_TAGGER")     # e.g. hf:models/tagger: model reads the question too
        if spec:
            from .tagger import build_tagger
            corpus.question_tagger = build_tagger(spec)
    else:
        data = make_synthetic(30, (80, 200))
        corpus = Corpus(data.products, data.reviews, get_embedder(embedder_spec), cfg)
    log = logging.getLogger("reviewqa")
    if qdrant:
        try:
            _retry(lambda: corpus.review_index.use_qdrant(qdrant, version=corpus.version), connect_tries)
            log.info("dense search: qdrant at %s", qdrant)
        except Exception as e:
            log.warning("qdrant unavailable (%s): using in-memory vectors", e)
    cache = None
    if with_cache:
        if redis_url:
            try:
                import redis
                client = redis.Redis.from_url(redis_url, socket_timeout=0.5)
                _retry(client.ping, connect_tries)
                from .agent import Answer
                cache = RedisSemanticCache(corpus.embedder, client, cfg.cache_threshold, ttl_s=cfg.cache_ttl_s,
                                           corpus_version=corpus.version, encode=lambda a: a.to_dict(),
                                           decode=lambda d: Answer(**d))
                log.info("semantic cache: redis at %s", redis_url)
            except Exception as e:
                log.warning("redis unavailable (%s): using in-process cache", e)
        if cache is None:
            cache = SemanticCache(corpus.embedder, cfg.cache_threshold, ttl_s=cfg.cache_ttl_s,
                                  max_entries=cfg.cache_max_entries, corpus_version=corpus.version)
        cache = FailSafeCache(cache)
    tiers = build_tiers(offline=offline_llm) if with_llm else None
    agent = ProductQAAgent(corpus, cache, tiers, metrics=MetricsLog(metrics_path), cfg=cfg)
    inner = getattr(cache, "inner", None)
    if isinstance(inner, RedisSemanticCache):           # share follow-up sessions between workers too
        from .session import RedisSessionStore
        agent.sessions = RedisSessionStore(inner.r)
    return agent


def agent_from_env() -> ProductQAAgent:
    """Used by the API/UI. REVIEWQA_INDEX = path to a saved index; unset = synthetic demo data."""
    return build_agent(os.environ.get("REVIEWQA_INDEX"), os.environ.get("REVIEWQA_EMBEDDER", "hash"),
                       metrics_path=os.environ.get("REVIEWQA_METRICS", "reviewqa_metrics.db"),
                       qdrant=os.environ.get("REVIEWQA_QDRANT") or None,
                       redis_url=os.environ.get("REVIEWQA_REDIS_URL") or None,
                       connect_tries=int(os.environ.get("REVIEWQA_CONNECT_TRIES", "15")))
