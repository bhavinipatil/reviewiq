"""Hybrid retrieval: BM25 (exact words) + dense vectors (meaning) fused with reciprocal rank
fusion (RRF). RRF uses only rank positions, so a BM25 score of 12.4 and a cosine of 0.7 can be
combined without pretending the numbers are comparable.

Per-product search builds a small BM25 index per product (lazily), so a question about one
product never scans the whole corpus.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .embeddings import Embedder

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set("""a an the is are was were be been it its this that these those of on in for to and or with as at by
from do does did how what which who when where why can could would should i you my your me we they them their
there any have has had not no so very really just""".split())


def tokenize(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def content_tokens(text: str) -> List[str]:
    return [w for w in tokenize(text) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: Sequence[List[str]], k1: float = 1.5, b: float = 0.75,
                 idf: Optional[Dict[str, float]] = None):
        self.N = len(docs)
        self.k1, self.b = k1, b
        self.dl = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.dl.mean()) if self.N else 1.0
        self.post: Dict[str, List[tuple]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.post[term].append((i, tf))
        if idf is None:
            idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}
        self.idf = idf

    def scores(self, q_tokens: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.N, dtype=np.float32)
        for t in set(q_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.post.get(t, ()):
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
        return out


class NumpyDense:
    """Default dense store: exact cosine over the in-memory matrix (vectors are L2-normalised)."""
    name = "numpy"

    def __init__(self, E: np.ndarray):
        self.E = E

    def top(self, qv: np.ndarray, idxs: np.ndarray, group: Optional[str], limit: int) -> Dict[int, float]:
        dn = self.E[idxs] @ qv
        order = np.argsort(-dn, kind="stable")[:limit]
        return {int(idxs[j]): float(dn[j]) for j in order}


class QdrantDense:
    """Same contract as NumpyDense, backed by a Qdrant collection (cosine, HNSW). Product filtering is a
    payload filter inside Qdrant, so a per-product question never scans other products.
    `location` is a URL (http://qdrant:6333), a local folder path, or ":memory:" for tests."""
    name = "qdrant"

    def __init__(self, E: np.ndarray, groups: Optional[List[str]], location: str = ":memory:",
                 collection: str = "reviews", version: str = "v0", batch: int = 1024):
        from qdrant_client import QdrantClient, models
        self.m = models
        if location.startswith("http"):
            self.client = QdrantClient(url=location)
        elif location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=location)
        self.collection = f"{collection}_{version}"         # a new index version never reuses stale vectors
        n, dim = E.shape
        exists = self.client.collection_exists(self.collection)
        if exists and self.client.count(self.collection, exact=True).count == n:
            self.reused = True
            return
        self.reused = False
        if exists:
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=models.VectorParams(
            size=dim, distance=models.Distance.COSINE))
        if groups is not None:
            self.client.create_payload_index(self.collection, "group", models.PayloadSchemaType.KEYWORD)
        for s in range(0, n, batch):
            e = min(n, s + batch)
            self.client.upsert(self.collection, points=models.Batch(
                ids=list(range(s, e)), vectors=E[s:e].astype(np.float32).tolist(),
                payloads=[{"group": groups[i]} if groups is not None else {} for i in range(s, e)]))

    def top(self, qv: np.ndarray, idxs: np.ndarray, group: Optional[str], limit: int) -> Dict[int, float]:
        flt = None
        if group is not None:
            flt = self.m.Filter(must=[self.m.FieldCondition(key="group", match=self.m.MatchValue(value=group))])
        res = self.client.query_points(self.collection, query=qv.astype(np.float32).tolist(),
                                       query_filter=flt, limit=limit, with_payload=False).points
        return {int(p.id): float(p.score) for p in res}


@dataclass
class Hit:
    idx: int
    score: float
    bm25: float = 0.0
    dense: float = 0.0


class HybridIndex:
    def __init__(self, texts: List[str], embedder: Embedder, groups: Optional[List[str]] = None,
                 rrf_k: int = 60, pool: int = 50, embeddings: Optional[np.ndarray] = None,
                 reranker: Optional[Callable[[str, List[str]], List[float]]] = None):
        self.texts = texts
        self.embedder = embedder
        self.rrf_k, self.pool = rrf_k, pool
        self.reranker = reranker
        self.tokens = [tokenize(t) for t in texts]
        self.E = embeddings if embeddings is not None else embedder.encode(texts)
        self.groups = groups
        self.dense = NumpyDense(self.E)
        self.bm25 = BM25(self.tokens)
        self.by_group: Dict[str, List[int]] = defaultdict(list)
        if groups is not None:
            for i, g in enumerate(groups):
                self.by_group[g].append(i)
        self._gb: Dict[str, BM25] = {}

    def use_qdrant(self, location: str = ":memory:", collection: str = "reviews", version: str = "v0") -> None:
        """Swap the dense store to Qdrant. Results are the same as the in-memory store (up to ties and
        HNSW approximation); BM25 and fusion are unchanged."""
        groups = self.groups
        if groups is None and self.by_group:              # indexes saved before this field existed
            groups = [""] * len(self.texts)
            for g, ids in self.by_group.items():
                for i in ids:
                    groups[i] = g
            self.groups = groups
        self.dense = QdrantDense(self.E, groups, location, collection, version)

    def __getstate__(self):                 # the Qdrant client is a live connection: never pickle it
        st = dict(self.__dict__)
        st["dense"] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if self.__dict__.get("dense") is None:
            self.dense = NumpyDense(self.E)
        self.__dict__.setdefault("groups", None)

    def _group_bm25(self, g: str) -> BM25:
        if g not in self._gb:
            self._gb[g] = BM25([self.tokens[i] for i in self.by_group[g]], idf=self.bm25.idf)
        return self._gb[g]

    def search(self, query: str, group: Optional[str] = None, k: int = 5, mode: str = "hybrid") -> List[Hit]:
        if group is not None:
            idxs = np.array(self.by_group.get(group, []), dtype=np.int64)
            if len(idxs) == 0:
                return []
            bm = self._group_bm25(group).scores(tokenize(query))
        else:
            idxs = np.arange(len(self.texts))
            bm = self.bm25.scores(tokenize(query))
        pos = {int(g): j for j, g in enumerate(idxs)}        # global review index -> local position
        dn = np.zeros(len(idxs), dtype=np.float32)
        dense_ranked: List[int] = []
        if mode != "bm25":
            qv = self.embedder.encode([query])[0]
            try:
                top = self.dense.top(qv, idxs, group, self.pool)
            except Exception:                            # vector DB down: answer from the in-memory vectors
                self.dense_errors = getattr(self, "dense_errors", 0) + 1
                top = NumpyDense(self.E).top(qv, idxs, group, self.pool)
            for g_idx, sc in sorted(top.items(), key=lambda x: -x[1]):
                j = pos.get(g_idx)
                if j is not None:
                    dn[j] = sc
                    dense_ranked.append(j)

        def ranked_bm() -> List[int]:
            order = np.argsort(-bm, kind="stable")[: self.pool]
            return [int(j) for j in order if bm[j] > 0]

        if mode == "bm25":
            fused = {j: float(bm[j]) for j in ranked_bm()}
        elif mode == "dense":
            fused = {j: float(dn[j]) for j in dense_ranked}
        else:
            fused = defaultdict(float)
            for lst in (ranked_bm(), dense_ranked):
                for rank, j in enumerate(lst):
                    fused[j] += 1.0 / (self.rrf_k + rank + 1)
        order = sorted(fused, key=lambda j: -fused[j])
        if self.reranker is not None and mode == "hybrid":
            cand = order[: self.pool]
            rs = self.reranker(query, [self.texts[int(idxs[j])] for j in cand])
            order = [j for _, j in sorted(zip(rs, cand), key=lambda x: -x[0])]
        return [Hit(int(idxs[j]), float(fused[j]), float(bm[j]), float(dn[j])) for j in order[:k]]
