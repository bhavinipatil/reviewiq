"""Production backends: Redis cache shared between workers, and graceful fallback when Redis/Qdrant fail."""
import copy

import pytest

from reviewqa.agent import Answer, ProductQAAgent
from reviewqa.app import build_agent
from reviewqa.cache import FailSafeCache, RedisSemanticCache
from reviewqa.llm import build_tiers
from reviewqa.metrics import MetricsLog

fakeredis = pytest.importorskip("fakeredis")


def _redis_cache(corpus, server):
    return FailSafeCache(RedisSemanticCache(corpus.embedder, fakeredis.FakeRedis(server=server), 0.9, 0.7,
                                            corpus_version=corpus.version, encode=lambda a: a.to_dict(),
                                            decode=lambda d: Answer(**d)))


def test_two_workers_share_the_redis_cache(synth, corpus):
    server = fakeredis.FakeServer()
    w1 = ProductQAAgent(corpus, _redis_cache(corpus, server), build_tiers(offline=True), metrics=MetricsLog())
    w2 = ProductQAAgent(corpus, _redis_cache(corpus, server), build_tiers(offline=True), metrics=MetricsLog())
    p = synth.products[0]
    q = f"How is the price on the {p.title}?"
    a1 = w1.ask(q)
    a2 = w2.ask(q)                                   # different worker, same Redis
    assert not a1.cache_hit and a2.cache_hit and a2.cost == 0
    assert a2.text == a1.text and a2.citations == a1.citations


class BrokenRedis:
    def __getattr__(self, name):
        def fail(*a, **k):
            raise ConnectionError("redis down")
        return fail


def test_redis_outage_degrades_to_cache_miss_not_an_error(synth, corpus):
    cache = FailSafeCache(RedisSemanticCache(corpus.embedder, BrokenRedis(), corpus_version=corpus.version))
    agent = ProductQAAgent(corpus, cache, build_tiers(offline=True), metrics=MetricsLog())
    p = synth.products[0]
    ans = agent.ask(f"How is the price on the {p.title}?")
    assert ans.text and ans.grounded and not ans.cache_hit
    assert cache.stats["errors"] >= 2                # get + put both failed and were counted


def test_build_agent_falls_back_when_services_are_unreachable():
    agent = build_agent(None, with_llm=False, qdrant="http://127.0.0.1:1", redis_url="redis://127.0.0.1:1/0")
    assert agent.cache.backend == "SemanticCache"
    assert type(agent.corpus.review_index.dense).__name__ == "NumpyDense"


def test_vector_db_failure_mid_request_uses_in_memory_vectors(synth, corpus):
    idx = copy.copy(corpus.review_index)
    ref = [h.dense for h in idx.search("battery", group=synth.products[0].asin, k=5, mode="dense")]

    class Down:
        name = "down"

        def top(self, *a, **k):
            raise ConnectionError("qdrant down")
    idx.dense = Down()
    got = [h.dense for h in idx.search("battery", group=synth.products[0].asin, k=5, mode="dense")]
    assert got == ref and idx.dense_errors == 1
