"""Opinion aggregation: the part that plain top-k RAG cannot do.

Plain RAG hands the LLM the 5 reviews most similar to the question. If the product has 400
reviews mentioning the zipper and 5 of those are glowing, the answer is wrong. Here we look at
every review that mentions the aspect, weight each by helpful votes, verified purchase and
recency, and report counts, a verdict, a trend and verbatim evidence. If too few reviews mention
the aspect, we say "not covered" instead of guessing.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .aspects import clean_quote
from .config import Config
from .corpus import Corpus


@dataclass
class Evidence:
    review_id: str
    quote: str
    stance: int
    weight: float
    rating: float
    repeats: int = 1                  # how many reviewers wrote this same sentence (shown once, all counted)


@dataclass
class AspectSummary:
    aspect: str
    asin: str
    reviews_total: int
    mentions: int
    positive: int
    negative: int
    neutral: int
    w_share_pos: Optional[float]      # helpful/verified/recency-weighted share of praise among opinions
    verdict: str                      # positive | negative | mixed | neutral | not_covered
    trend: Optional[str] = None
    evidence_pos: List[Evidence] = field(default_factory=list)
    evidence_neg: List[Evidence] = field(default_factory=list)
    evidence_neu: List[Evidence] = field(default_factory=list)   # mention the topic without praise or complaint


def verdict_from_counts(pos: int, neg: int, mentions: int, share_pos: Optional[float], cfg: Config) -> str:
    if mentions < cfg.min_mentions:
        return "not_covered"
    if pos + neg == 0 or share_pos is None:
        return "neutral"
    if share_pos >= cfg.positive_share:
        return "positive"
    if share_pos <= cfg.negative_share:
        return "negative"
    return "mixed"


# A complaint that is really about a different product ("Cheap ones leak", "Tried a lower priced filter but it
# leaked", "bought another brand that worked"). The tagger counts it for this product; we keep the count but show
# such sentences after the other complaints. Complaints only: on the praise side these phrases are usually praise
# for this product ("better than other brands"). About 2 in 3 matches on the real index are about another product.
OTHER_PRODUCT = re.compile(
    r"\b(cheap(er)? ones|lower[- ]priced (ones?|filters?|brands?|versions?)|tried an? (cheaper|lower[- ]priced|less "
    r"expensive|different|generic|cheap)|another brand|other brands?|(an?|the) off[- ]brand (one|filter|version)|dupes?|"
    r"knock[- ]?offs?|previous(ly)? (bought|used|tried|had|purchased)|before (this|these|switching))\b", re.I)


def other_product_last(ev: List["Evidence"]) -> List["Evidence"]:
    """Complaints about this product first; complaints that mention another product after them (order kept)."""
    return [e for e in ev if not OTHER_PRODUCT.search(e.quote)] + [e for e in ev if OTHER_PRODUCT.search(e.quote)]


def summarize_aspect(corpus: Corpus, asin: str, aspect: str, cfg: Optional[Config] = None,
                     full: bool = False) -> AspectSummary:
    """Counts and quotes for one product and topic. full=True keeps every distinct quote (for 'read all reviews');
    otherwise the best evidence_pool quotes per side."""
    cfg = cfg or corpus.cfg
    rows = corpus.aspect_index.get(asin, {}).get(aspect, [])
    total = getattr(corpus, "unique_count", {}).get(asin) or len(corpus.by_asin.get(asin, []))
    _, newest = corpus.ts_range.get(asin, (0, 0))

    pos = neg = neu = 0
    wp = wn = 0.0
    ev_pos: List[Evidence] = []
    ev_neg: List[Evidence] = []
    ev_neu: List[Evidence] = []
    opinions = []  # (ts, stance) for the trend
    for ridx, stance, quote in rows:
        r = corpus.reviews[ridx]
        age_years = max(0.0, (newest - r.ts) / (365.25 * 86400))
        w = (1.0 + math.log1p(r.helpful)) * (1.25 if r.verified else 1.0) * 0.5 ** (age_years / cfg.half_life_years)
        if stance > 0:
            pos += 1
            wp += w
            ev_pos.append(Evidence(r.id, clean_quote(quote, cfg.max_quote_chars), 1, w, r.rating))
            opinions.append((r.ts, 1))
        elif stance < 0:
            neg += 1
            wn += w
            ev_neg.append(Evidence(r.id, clean_quote(quote, cfg.max_quote_chars), -1, w, r.rating))
            opinions.append((r.ts, -1))
        else:
            neu += 1
            ev_neu.append(Evidence(r.id, clean_quote(quote, cfg.max_quote_chars), 0, w, r.rating))

    mentions = len(rows)
    share = wp / (wp + wn) if (wp + wn) > 0 else None
    verdict = verdict_from_counts(pos, neg, mentions, share, cfg)

    trend = None
    if len(opinions) >= 9 and verdict != "not_covered":
        opinions.sort()
        third = len(opinions) // 3
        old, new = opinions[:third], opinions[-third:]
        k_old = sum(1 for _, s in old if s < 0)
        k_new = sum(1 for _, s in new if s < 0)
        neg_old, neg_new = k_old / len(old), k_new / len(new)
        # two-proportion z-test: a gap only counts as a trend if it is unlikely to be sampling noise
        pooled = (k_old + k_new) / (len(old) + len(new))
        se = math.sqrt(pooled * (1 - pooled) * (1 / len(old) + 1 / len(new)))
        z = (neg_new - neg_old) / se if se > 0 else 0.0
        if abs(z) >= cfg.trend_z:
            if neg_new - neg_old >= cfg.trend_gap:
                trend = "more complaints in recent reviews than in older ones"
            elif neg_old - neg_new >= cfg.trend_gap:
                trend = "fewer complaints in recent reviews than in older ones"

    def top(ev):
        # one card per distinct sentence: "Works great." written by 5 people is shown once (all 5 still count)
        out, seen = [], {}
        for e in sorted(ev, key=lambda e: -e.weight):
            k = " ".join(e.quote.lower().split())
            if k in seen:
                seen[k].repeats += 1
            else:
                seen[k] = e
                out.append(e)
        return out if full else out[: max(cfg.quotes_per_side, getattr(cfg, "evidence_pool", 30))]
    return AspectSummary(aspect, asin, total, mentions, pos, neg, neu,
                         None if share is None else round(share, 3), verdict, trend, top(ev_pos),
                         other_product_last(top(ev_neg)), top(ev_neu))


_QVEC: dict = {}                 # quote text -> embedding (quotes repeat across questions: encode each once)
_QVEC_MAX = 200_000


def _quote_vectors(embedder, texts):
    import numpy as np
    key = getattr(embedder, "name", "emb")
    todo = [t for t in dict.fromkeys(texts) if (key, t) not in _QVEC]
    if todo:
        if len(_QVEC) + len(todo) > _QVEC_MAX:
            _QVEC.clear()
        for t, v in zip(todo, embedder.encode(todo)):
            _QVEC[(key, t)] = v
    return np.stack([_QVEC[(key, t)] for t in texts])


def rerank_evidence(summary: "AspectSummary", query: str, embedder) -> "AspectSummary":
    """Order each side's quotes by how well they match the question (cosine similarity of sentence
    embeddings), using helpful-vote weight only to break near-ties. The tagger sometimes files a sentence under
    a topic it barely touches ("best option with the most sales" under price); this keeps such sentences
    out of the first quotes the user sees. Counts are not changed, only the order of the quotes."""
    import numpy as np
    for side in ("evidence_pos", "evidence_neg", "evidence_neu"):
        ev = getattr(summary, side)
        if len(ev) < 2:
            continue
        q = embedder.encode([query])[0]
        m = _quote_vectors(embedder, [e.quote for e in ev])
        sims = m @ q / (np.linalg.norm(m, axis=1) * (np.linalg.norm(q) or 1.0) + 1e-9)
        order = sorted(range(len(ev)), key=lambda i: (-round(float(sims[i]), 2), -ev[i].weight))
        ranked = [ev[i] for i in order]
        setattr(summary, side, other_product_last(ranked) if side == "evidence_neg" else ranked)
    return summary


def about_other_product(quote: str) -> bool:
    return bool(OTHER_PRODUCT.search(quote or ""))


def all_reviews(corpus: Corpus, asin: str, aspect: str, query: str = "", cfg: Optional[Config] = None) -> dict:
    """Every review sentence about one topic for one product, for 'read all reviews': praise, complaints and
    reviews that just mention the topic. Each list adds up to its count on the card (one row per review; the same
    sentence written by several reviewers is listed once with repeats=N). Ordered by relevance to the query when
    the relevance model is on (else by helpful votes / verified / recency); complaints that mention another product
    ("cheap ones leak") are listed after the other complaints. Each quote is checked word-for-word."""
    cfg = cfg or corpus.cfg
    s = summarize_aspect(corpus, asin, aspect, cfg, full=True)
    if getattr(cfg, "quote_rerank", False) and getattr(corpus, "embedder", None) is not None:
        try:
            s = rerank_evidence(s, query or aspect, corpus.embedder)
        except Exception:                               # relevance model unavailable: keep helpful-vote order
            pass
    ok = lambda e: corpus.verify_quote(e.review_id, e.quote)
    return {"positive": s.positive, "negative": s.negative, "neutral": s.neutral,
            "pos": [e for e in s.evidence_pos if ok(e)],
            "neg": other_product_last([e for e in s.evidence_neg if ok(e)]),
            "neu": [e for e in s.evidence_neu if ok(e)]}
