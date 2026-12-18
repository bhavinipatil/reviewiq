"""Semantic cache.

Design choices:
  * The cache key is a SCOPE = (product id, set of detected aspects). A cached answer about the
    zipper of product A can never be returned for a question about product B or about the price.
    This removes the classic semantic-cache failure (similar words, different intent) for the
    cases we can detect structurally.
  * Inside a scope we still require embedding similarity >= a threshold, so "how is the battery?"
    does not return the answer to "does the battery have a USB-C port?".
  * Entries expire (TTL) and are tied to a corpus version, so new reviews never get hidden
    behind stale answers.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .embeddings import Embedder

Scope = Tuple[str, Tuple[str, ...]]


def _norm(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", q.lower())).strip()


@dataclass
class CacheEntry:
    emb: np.ndarray
    value: Any
    ts: float
    corpus_version: str
    qnorm: str


CACHE_SCHEMA = "3"     # bump when the saved Answer format changes, so old saved answers are never served


class SemanticCache:
    def __init__(self, embedder: Embedder, threshold: float = 0.90, aspect_threshold: float = 0.70,
                 ttl_s: float = 3600, max_entries: int = 20000, corpus_version: str = "v0", clock=time.time):
        self.embedder = embedder
        self.threshold = threshold                # free-form questions (no aspect detected)
        self.aspect_threshold = aspect_threshold  # questions whose aspects were detected (scope already narrow)
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.corpus_version = f"s{CACHE_SCHEMA}:{corpus_version}"
        self.clock = clock
        self.entries: Dict[Scope, List[CacheEntry]] = {}
        self.stats = {"exact": 0, "semantic": 0, "miss": 0, "evicted": 0}
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def get(self, question: str, scope: Scope) -> Optional[Any]:
        lst = self.entries.get(scope)
        if not lst:
            self.stats["miss"] += 1
            return None
        now = self.clock()
        fresh = [e for e in lst if now - e.ts <= self.ttl_s and e.corpus_version == self.corpus_version]
        self._count -= len(lst) - len(fresh)
        self.entries[scope] = fresh
        qn = _norm(question)
        for e in fresh:
            if e.qnorm == qn:
                self.stats["exact"] += 1
                return e.value
        if fresh:
            qv = self.embedder.encode([question])[0]
            thr = self.aspect_threshold if scope[1] else self.threshold
            sims = np.array([float(e.emb @ qv) for e in fresh])
            j = int(sims.argmax())
            if sims[j] >= thr:
                self.stats["semantic"] += 1
                return fresh[j].value
        self.stats["miss"] += 1
        return None

    def put(self, question: str, scope: Scope, value: Any) -> None:
        if self._count >= self.max_entries:
            oldest = min(((s, e.ts) for s, l in self.entries.items() for e in l[:1]), key=lambda x: x[1], default=None)
            if oldest and self.entries[oldest[0]]:
                self.entries[oldest[0]].pop(0)
                self._count -= 1
                self.stats["evicted"] += 1
        emb = self.embedder.encode([question])[0]
        self.entries.setdefault(scope, []).append(
            CacheEntry(emb, value, self.clock(), self.corpus_version, _norm(question)))
        self._count += 1

    def invalidate(self, asin: Optional[str] = None) -> int:
        removed = 0
        for scope in list(self.entries):
            if asin is None or scope[0] == asin:
                removed += len(self.entries.pop(scope))
        self._count -= removed
        return removed

    @property
    def hit_rate(self) -> float:
        hits = self.stats["exact"] + self.stats["semantic"]
        total = hits + self.stats["miss"]
        return hits / total if total else 0.0


class RedisSemanticCache:
    """Same contract as SemanticCache, stored in Redis so several API workers (or restarts) share it.

    Layout: one Redis list per scope, key  <prefix>:<corpus_version>:<asin>:<aspect|aspect>.
    Each item is JSON {q: normalised question, e: base64 float32 embedding, ts, v: encoded value}.
    * The corpus version is part of the key, so a rebuilt index never serves old answers.
    * Each key gets a Redis EXPIRE (2 x TTL) as a safety net; freshness is still checked with `ts`.
    * Each scope keeps at most `max_per_scope` newest items (LTRIM). Global memory is capped by
      Redis itself (maxmemory + allkeys-lru in docker-compose).
    Values must be JSON-serialisable after `encode` (the app passes Answer.to_dict / Answer(**d))."""

    def __init__(self, embedder: Embedder, client, threshold: float = 0.90, aspect_threshold: float = 0.70,
                 ttl_s: float = 3600, max_per_scope: int = 200, corpus_version: str = "v0", clock=time.time,
                 encode=lambda v: v, decode=lambda d: d, prefix: str = "rqa"):
        self.embedder, self.r = embedder, client
        self.threshold, self.aspect_threshold = threshold, aspect_threshold
        self.ttl_s, self.max_per_scope = ttl_s, max_per_scope
        self.corpus_version, self.clock = corpus_version, clock
        self.encode, self.decode, self.prefix = encode, decode, prefix
        self.stats = {"exact": 0, "semantic": 0, "miss": 0, "evicted": 0}

    def _key(self, scope: Scope) -> str:
        return f"{self.prefix}:s{CACHE_SCHEMA}:{self.corpus_version}:{scope[0]}:{'|'.join(scope[1])}"

    def __len__(self) -> int:
        return sum(self.r.llen(k) for k in self.r.scan_iter(f"{self.prefix}:s{CACHE_SCHEMA}:{self.corpus_version}:*"))

    def get(self, question: str, scope: Scope) -> Optional[Any]:
        import base64
        import json
        raw = self.r.lrange(self._key(scope), 0, -1)
        now = self.clock()
        items = [json.loads(x) for x in raw]
        fresh = [it for it in items if now - it["ts"] <= self.ttl_s]
        qn = _norm(question)
        for it in reversed(fresh):                         # newest first
            if it["q"] == qn:
                self.stats["exact"] += 1
                return self.decode(it["v"])
        if fresh:
            qv = self.embedder.encode([question])[0]
            embs = np.stack([np.frombuffer(base64.b64decode(it["e"]), dtype=np.float32) for it in fresh])
            sims = embs @ qv.astype(np.float32)
            j = int(sims.argmax())
            if sims[j] >= (self.aspect_threshold if scope[1] else self.threshold):
                self.stats["semantic"] += 1
                return self.decode(fresh[j]["v"])
        self.stats["miss"] += 1
        return None

    def put(self, question: str, scope: Scope, value: Any) -> None:
        import base64
        import json
        emb = self.embedder.encode([question])[0].astype(np.float32)
        item = json.dumps({"q": _norm(question), "e": base64.b64encode(emb.tobytes()).decode(),
                           "ts": self.clock(), "v": self.encode(value)})
        k = self._key(scope)
        pipe = self.r.pipeline()
        pipe.rpush(k, item)
        pipe.ltrim(k, -self.max_per_scope, -1)
        pipe.expire(k, int(2 * self.ttl_s) + 1)
        n_before = pipe.execute()[0]
        if n_before > self.max_per_scope:
            self.stats["evicted"] += n_before - self.max_per_scope

    def invalidate(self, asin: Optional[str] = None) -> int:
        pat = f"{self.prefix}:*" if asin is None else f"{self.prefix}:*:{asin}:*"
        removed = 0
        for k in list(self.r.scan_iter(pat)):
            removed += self.r.llen(k)
            self.r.delete(k)
        return removed

    @property
    def hit_rate(self) -> float:
        hits = self.stats["exact"] + self.stats["semantic"]
        total = hits + self.stats["miss"]
        return hits / total if total else 0.0


class FailSafeCache:
    """Wraps any cache. If the backend (e.g. Redis) errors, the request continues as a cache miss
    instead of failing; errors are counted so monitoring can alert on them."""

    def __init__(self, inner):
        self.inner = inner
        self.errors = 0

    def __bool__(self) -> bool:          # an empty cache is still a cache (len() would make it falsy)
        return True

    def get(self, question: str, scope: Scope):
        try:
            return self.inner.get(question, scope)
        except Exception:
            self.errors += 1
            return None

    def put(self, question: str, scope: Scope, value) -> None:
        try:
            self.inner.put(question, scope, value)
        except Exception:
            self.errors += 1

    def invalidate(self, asin: Optional[str] = None) -> int:
        try:
            return self.inner.invalidate(asin)
        except Exception:
            self.errors += 1
            return 0

    def __len__(self) -> int:
        try:
            return len(self.inner)
        except Exception:
            return 0

    @property
    def stats(self):
        return {**self.inner.stats, "errors": self.errors}

    @property
    def hit_rate(self) -> float:
        return self.inner.hit_rate

    @property
    def backend(self) -> str:
        return type(self.inner).__name__
