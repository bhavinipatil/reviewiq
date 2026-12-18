from __future__ import annotations

from typing import List

import numpy as np


class Embedder:
    dim: int = 0
    name: str = "base"

    def encode(self, texts: List[str]) -> np.ndarray:  # returns L2-normalised float32 (n, dim)
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Offline, deterministic, no download. Lexical (word + bigram hashing), so it does NOT
    understand paraphrases. Use it for tests and quick runs; use SentenceTransformerEmbedder for
    real semantic search."""

    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.dim = dim
        self.name = f"hash:{dim}"
        self._v = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False,
                                    norm="l2", stop_words="english", lowercase=True)

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._v.transform(texts).toarray().astype(np.float32)


class SentenceTransformerEmbedder(Embedder):
    """Real semantic embeddings (needs `pip install sentence-transformers` and a model download)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self._m = SentenceTransformer(model, device=device)
        self.dim = int(self._m.get_sentence_embedding_dimension())
        self.name = f"st:{model}"
        self._bs = batch_size

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._m.encode(texts, batch_size=self._bs, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 2000).astype(np.float32)


def get_embedder(spec: str = "hash") -> Embedder:
    """spec: 'hash' | 'hash:2048' | 'st' | 'st:<model name>'"""
    if spec.startswith("hash"):
        return HashingEmbedder(int(spec.split(":")[1]) if ":" in spec else 1024)
    if spec.startswith("st"):
        return SentenceTransformerEmbedder(spec.split(":", 1)[1]) if ":" in spec \
            else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder spec: {spec}")
