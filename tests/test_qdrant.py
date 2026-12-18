"""The Qdrant store must give the same search results as the in-memory store."""
import copy
import pickle

import pytest

pytest.importorskip("qdrant_client")

from reviewqa.retrieval import HybridIndex, NumpyDense, QdrantDense

QUESTIONS = ["is the battery good", "does it break easily", "is it worth the price", "how loud is it",
             "easy to install", "does it fit", "shipping was slow", "looks nice", "leaks water",
             "hard to clean", "gets hot", "bluetooth keeps disconnecting"]


@pytest.fixture(scope="module")
def pair(corpus):
    a = corpus.review_index
    b = copy.copy(a)                       # same texts/tokens/vectors, separate dense store
    b.use_qdrant(":memory:", version=corpus.version)
    return a, b


def _scores(hits):
    return [round(h.dense, 4) for h in hits]


def test_qdrant_matches_numpy_per_product_and_global(synth, pair):
    """Same top dense scores for every product x question. (The test embedder gives many reviews exactly
    the same score, so we compare scores, not ids: tied reviews may come back in a different order.)"""
    a, b = pair
    assert isinstance(a.dense, NumpyDense) and isinstance(b.dense, QdrantDense)
    for p in synth.products:
        for q in QUESTIONS:
            ha = a.search(q, group=p.asin, k=10, mode="dense")
            hb = b.search(q, group=p.asin, k=10, mode="dense")
            assert _scores(ha) == _scores(hb), (p.asin, q)
            assert all(b.groups[h.idx] == p.asin for h in hb)          # the filter never leaks other products
            hyb = b.search(q, group=p.asin, k=5, mode="hybrid")
            assert all(b.groups[h.idx] == p.asin for h in hyb)
    assert _scores(a.search("battery dies fast", k=10, mode="dense")) == \
        _scores(b.search("battery dies fast", k=10, mode="dense"))


def test_qdrant_index_pickles_without_the_client(pair):
    _, b = pair
    c = pickle.loads(pickle.dumps(b))
    assert isinstance(c.dense, NumpyDense)


def test_qdrant_collection_reused_for_same_version(corpus, tmp_path):
    a = copy.copy(corpus.review_index)
    a.use_qdrant(str(tmp_path / "q"), version="t1")
    assert not a.dense.reused
    a.dense.client.close()
    b = copy.copy(corpus.review_index)
    b.use_qdrant(str(tmp_path / "q"), version="t1")
    assert b.dense.reused


def test_index_saved_by_older_code_still_loads(corpus):
    """Your real index.pkl was saved before `dense`/`groups` existed: it must load and search the same."""
    from reviewqa.retrieval import HybridIndex
    a = corpus.review_index
    old_state = {k: v for k, v in a.__dict__.items() if k not in ("dense", "groups", "dense_errors")}
    b = HybridIndex.__new__(HybridIndex)
    b.__setstate__(dict(old_state))
    assert isinstance(b.dense, NumpyDense) and b.groups is None
    q, g = "battery", next(iter(a.by_group))
    assert [h.idx for h in a.search(q, group=g, k=5)] == [h.idx for h in b.search(q, group=g, k=5)]
    b.use_qdrant(":memory:", version="old")                 # groups rebuilt from by_group
    assert all(b.groups[i] == gg for gg, ids in a.by_group.items() for i in ids)
