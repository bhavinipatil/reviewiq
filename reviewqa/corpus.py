"""Corpus = products + reviews + everything precomputed at index time:
  * a hybrid (BM25 + dense) index over reviews, and one over product titles
  * an aspect annotation for every review and an inverted index asin -> aspect -> mentions
That precomputation is what lets us answer "how many reviewers complain about X?" by looking at
EVERY review that mentions X, not just the 5 that retrieval happens to return.
"""
from __future__ import annotations

import hashlib
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


from .aspects import AspectMention, overview_intent, question_topics
from .config import Config
from .embeddings import Embedder, get_embedder
from .retrieval import HybridIndex, content_tokens
from .schema import Product, Review
from .tagger import RuleTagger, Tagger


def review_text_for_index(r: Review) -> str:
    return f"{r.title}. {r.text}" if r.title else r.text


class Corpus:
    def __init__(self, products: List[Product], reviews: List[Review], embedder: Embedder,
                 cfg: Optional[Config] = None, _state: Optional[dict] = None, reranker=None,
                 tagger: Optional[Tagger] = None):
        self.cfg = cfg or Config()
        self.embedder = embedder
        self.products: Dict[str, Product] = {p.asin: p for p in products}
        self._plist = list(self.products.values())
        self.reviews = reviews
        self.by_asin: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(reviews):
            self.by_asin[r.asin].append(i)
        self.rid_to_idx = {r.id: i for i, r in enumerate(reviews)}

        if _state:
            self.annotations: List[Dict[str, AspectMention]] = _state["annotations"]
            e_rev, e_prod = _state["E_rev"], _state["E_prod"]
            self.tagger_name = _state.get("tagger", "rules")
        else:
            # The tagger decides which topics each review talks about and whether it is praise or complaint.
            # Default = word-list rules (offline demo). For real use pass an HFTagger (see README).
            tagger = tagger or RuleTagger()
            self.annotations = tagger.annotate_many([r.text for r in reviews], self.cfg.max_quote_chars)
            self.tagger_name = tagger.name
            e_rev = e_prod = None
        self.question_tagger: Optional[Tagger] = None     # optional: understand which topic a QUESTION is about

        # The same review often appears twice (Amazon shows it on several colour/size variants of one product).
        # Exact copies (same product, text, date and stars) are counted once.
        seen_rev, self.duplicates = set(), set()
        for i, r in enumerate(reviews):
            key = (r.asin, " ".join(r.text.lower().split()), r.ts, r.rating)
            if key in seen_rev:
                self.duplicates.add(i)
            seen_rev.add(key)
        self.unique_count: Dict[str, int] = defaultdict(int)
        for i, r in enumerate(reviews):
            if i not in self.duplicates:
                self.unique_count[r.asin] += 1

        self.aspect_index: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = defaultdict(lambda: defaultdict(list))
        for i, ann in enumerate(self.annotations):
            if i in self.duplicates:
                continue
            asin = reviews[i].asin
            for a, m in ann.items():
                self.aspect_index[asin][a].append((i, m.stance, m.quote))

        self.ts_range: Dict[str, Tuple[int, int]] = {}
        for asin, idxs in self.by_asin.items():
            ts = [reviews[i].ts for i in idxs]
            self.ts_range[asin] = (min(ts), max(ts))

        self.review_index = HybridIndex([review_text_for_index(r) for r in reviews], embedder,
                                        groups=[r.asin for r in reviews], rrf_k=self.cfg.rrf_k,
                                        pool=self.cfg.pool, embeddings=e_rev, reranker=reranker)
        self.product_index = HybridIndex([p.title for p in self._plist], embedder,
                                         rrf_k=self.cfg.rrf_k, pool=self.cfg.pool, embeddings=e_prod)
        max_ts = max((r.ts for r in reviews), default=0)
        self.version = hashlib.sha1(f"{len(reviews)}-{max_ts}-{len(products)}".encode()).hexdigest()[:8]

    # ---- product lookup -------------------------------------------------
    def resolve_product(self, question: str) -> Optional[str]:
        """Find which product a question is about from its title words (needs >=2 matching words)."""
        qt = set(content_tokens(question))
        for h in self.product_index.search(question, k=3, mode="bm25"):
            p = self._plist[h.idx]
            tt = set(content_tokens(p.title))
            if len(qt & tt) >= (2 if len(tt) >= 3 else 1):
                return p.asin
        return None

    def question_aspects(self, question: str) -> List[str]:
        """Topics a question asks about. Topic words first (very precise); only when they find nothing is the
        model tagger asked (it catches phrasings the word list misses). Chosen on the dev split of
        data/question_eval.jsonl: words 75.9%, model 75.9%, words-then-model 83.1% (test 87.7%, measured once).
        Overview questions ("what's wrong with it?") never go to the model: they are about all topics."""
        found = question_topics(question)
        if not found and self.question_tagger is not None and not overview_intent(question):
            found = list(self.question_tagger.tag_sentences([question])[0])
        return found

    def suggest_products(self, question: str, k: int = 3) -> List[Product]:
        return [self._plist[h.idx] for h in self.product_index.search(question, k=k, mode="hybrid")]

    # ---- citation check -------------------------------------------------
    def verify_quote(self, review_id: str, quote: str) -> bool:
        """A citation is valid only if the quote appears word for word in that review."""
        i = self.rid_to_idx.get(review_id)
        return i is not None and quote in self.reviews[i].text

    # ---- persistence ----------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"products": self._plist, "reviews": self.reviews, "annotations": self.annotations,
                         "E_rev": self.review_index.E, "E_prod": self.product_index.E,
                         "embedder": self.embedder.name, "cfg": self.cfg, "tagger": self.tagger_name}, f, protocol=4)

    @classmethod
    def load(cls, path: str, embedder: Optional[Embedder] = None, reranker=None) -> "Corpus":
        with open(path, "rb") as f:
            s = pickle.load(f)
        emb = embedder or get_embedder(s["embedder"])
        if emb.name != s["embedder"]:
            raise ValueError(f"index was built with {s['embedder']} but got {emb.name}; "
                             f"rebuild the index or load with the same embedder")
        return cls(s["products"], s["reviews"], emb, s["cfg"], _state=s, reranker=reranker)
