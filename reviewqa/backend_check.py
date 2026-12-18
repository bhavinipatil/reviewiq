"""Check a vector DB backend against the in-memory search on a REAL index (not toy data):
same top-k results (overlap@k) and the latency of each."""
from __future__ import annotations

import copy
import json
import random
import time

import numpy as np


def check_qdrant(corpus, location: str = ":memory:", questions_path: str = "data/question_eval.jsonl",
                 n_products: int = 50, k: int = 10, seed: int = 0) -> dict:
    qs = [json.loads(l)["q"] for l in open(questions_path) if l.strip()]
    rnd = random.Random(seed)
    asins = rnd.sample(sorted(corpus.products), min(n_products, len(corpus.products)))
    a = corpus.review_index
    t0 = time.perf_counter()
    b = copy.copy(a)
    b.use_qdrant(location, version=corpus.version)
    load_s = time.perf_counter() - t0
    overlaps, score_eq, ta, tb = [], [], [], []
    for asin in asins:
        for q in rnd.sample(qs, 5):
            s = time.perf_counter(); ha = a.search(q, group=asin, k=k, mode="dense"); ta.append(time.perf_counter() - s)
            s = time.perf_counter(); hb = b.search(q, group=asin, k=k, mode="dense"); tb.append(time.perf_counter() - s)
            ra, rb = [h.idx for h in ha], [h.idx for h in hb]
            if ra:
                overlaps.append(len(set(ra) & set(rb)) / len(ra))
                # tied scores can come back in any order, so also compare the score lists themselves
                score_eq.append(float(np.allclose([h.dense for h in ha], [h.dense for h in hb], atol=1e-4)))
    ms = lambda xs, p: round(1000 * float(np.percentile(xs, p)), 2)
    return {"queries": len(overlaps), f"overlap@{k}": round(float(np.mean(overlaps)), 4),
            "min_overlap": round(float(np.min(overlaps)), 3),
            "same_scores": round(float(np.mean(score_eq)), 4), "numpy_p50_ms": ms(ta, 50), "numpy_p95_ms": ms(ta, 95),
            "qdrant_p50_ms": ms(tb, 50), "qdrant_p95_ms": ms(tb, 95), "qdrant_load_s": round(load_s, 1),
            "reused_collection": b.dense.reused}
