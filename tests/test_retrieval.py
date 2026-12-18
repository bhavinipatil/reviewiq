from reviewqa.embeddings import get_embedder
from reviewqa.retrieval import BM25, HybridIndex, tokenize

DOCS = [
    "Error code E45 means the export job timed out, retry with a smaller batch.",
    "How to reset your password and recover a locked account.",
    "Refund policy allows returns within thirty days of purchase.",
    "Export jobs can fail when the batch is too large, split the file.",
    "Billing invoices are sent on the first of each month.",
]


def test_bm25_finds_exact_identifier():
    bm = BM25([tokenize(d) for d in DOCS])
    s = bm.scores(tokenize("E45"))
    assert int(s.argmax()) == 0 and s[0] > 0 and (s[1:] == 0).all()


def test_hybrid_returns_both_exact_and_related():
    idx = HybridIndex(DOCS, get_embedder("hash"))
    top = [h.idx for h in idx.search("export job error E45", k=2, mode="hybrid")]
    assert 0 in top


def test_group_restriction_never_leaks_other_groups():
    groups = ["a", "a", "b", "b", "b"]
    idx = HybridIndex(DOCS, get_embedder("hash"), groups=groups)
    for mode in ("bm25", "dense", "hybrid"):
        for h in idx.search("export batch refund billing", group="a", k=5, mode=mode):
            assert groups[h.idx] == "a"
    assert idx.search("anything", group="missing") == []


def test_rrf_uses_ranks_not_scores():
    idx = HybridIndex(DOCS, get_embedder("hash"), rrf_k=60)
    hits = idx.search("export batch", k=3, mode="hybrid")
    # fused scores are sums of 1/(k+rank): always <= 2/(k+1)
    assert all(h.score <= 2 / 61 + 1e-9 for h in hits)
