import pytest

from reviewqa.cache import RedisSemanticCache, SemanticCache
from reviewqa.embeddings import get_embedder

# every behaviour test runs against BOTH backends: in-memory and Redis (fakeredis in tests)
BACKEND = "memory"


@pytest.fixture(autouse=True, params=["memory", "redis"])
def backend(request):
    global BACKEND
    if request.param == "redis":
        pytest.importorskip("fakeredis")
    BACKEND = request.param
    yield request.param


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(clock=None, **kw):
    if BACKEND == "redis":
        import fakeredis
        kw.pop("max_entries", None)
        return RedisSemanticCache(get_embedder("hash"), fakeredis.FakeRedis(), clock=clock or Clock(), **kw)
    return SemanticCache(get_embedder("hash"), clock=clock or Clock(), **kw)


def test_exact_and_semantic_hit_within_scope():
    c = make(threshold=0.9, aspect_threshold=0.5)
    scope = ("A", ("battery",))
    c.put("how is the battery", scope, "ANSWER")
    assert c.get("How is the battery?", scope) == "ANSWER"                  # exact after normalisation
    assert c.get("any problems with the battery", scope) == "ANSWER"       # semantic
    assert c.stats["exact"] == 1 and c.stats["semantic"] == 1


def test_scope_isolation_between_products_and_aspects():
    c = make(aspect_threshold=0.0)
    c.put("how is the battery", ("A", ("battery",)), "A-battery")
    assert c.get("how is the battery", ("B", ("battery",))) is None        # other product
    assert c.get("how is the battery", ("A", ("sound",))) is None          # other aspect


def test_different_intent_does_not_hit():
    c = make(threshold=0.9, aspect_threshold=0.7)
    scope = ("A", ())
    c.put("does the battery have a usb c port", scope, "PORT-ANSWER")
    assert c.get("is the battery compatible with older models", scope) is None


def test_ttl_expiry_and_corpus_version():
    clock = Clock()
    c = make(clock, ttl_s=100, corpus_version="v1")
    scope = ("A", ("battery",))
    c.put("how is the battery", scope, "X")
    clock.t = 50
    assert c.get("how is the battery", scope) == "X"
    clock.t = 500
    assert c.get("how is the battery", scope) is None                      # expired
    c.put("how is the battery", scope, "Y")
    c.corpus_version = "v2"                                                  # new reviews arrived
    assert c.get("how is the battery", scope) is None


def test_invalidate_by_product():
    c = make()
    c.put("q", ("A", ()), 1)
    c.put("q", ("B", ()), 2)
    assert c.invalidate("A") == 1 and len(c) == 1


def test_cache_keys_include_a_schema_version():
    import fakeredis
    from reviewqa.cache import CACHE_SCHEMA, RedisSemanticCache
    r = fakeredis.FakeRedis()
    c = RedisSemanticCache(get_embedder("hash"), r, corpus_version="v1")
    c.put("q", ("A", ()), {"x": 1})
    assert any(f"s{CACHE_SCHEMA}:" in k.decode() for k in r.keys("*"))
