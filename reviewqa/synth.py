"""Synthetic review generator WITH ground truth.

Why it exists: the real Amazon data has no labels for "how many reviewers complain about the
zipper", so on real data we can only measure citations, cache and cost. Here we generate
reviews from known hidden opinions, so we can check the counting logic exactly.

Note: this tests the LOGIC (aggregation, abstention, caching). It is not evidence of
quality on real reviews; report quality numbers from the real index only.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from .aspects import ASPECT_NOUNS, ASPECTS
from .schema import Product, Review

BRANDS = ["Zephyr", "Nimbus", "Orion", "Kestrel", "Atlas", "Lumen", "Vertex", "Aurora", "Pinnacle", "Solace"]
NOUNS = ["laptop backpack", "wireless earbuds", "air fryer", "robot vacuum", "bluetooth speaker", "standing desk",
         "gaming mouse", "smart kettle", "travel suitcase", "portable monitor"]

POS_TPL = ["The {kw} is {adj}.", "I was really happy with the {kw}.", "{Kw} is {adj}, highly recommend.",
           "Honestly the {kw} turned out {adj}."]
POS_ADJ = ["great", "excellent", "fantastic", "solid", "amazing", "perfect"]
NEG_TPL = ["The {kw} is {adj}.", "Very disappointed with the {kw}.", "{Kw} is {adj}, would not recommend.",
           "Sadly the {kw} turned out {adj}."]
NEG_ADJ = ["terrible", "poor", "awful", "bad", "disappointing"]
NEU_TPL = ["I have no strong feelings about the {kw}.", "The {kw} is what you would expect.",
           "Not sure what to say about the {kw}."]
# Phrases the rule-based classifier is NOT built for (keeps the eval fair):
HARD_POS = ["The {kw} is a keeper.", "No complaints about the {kw}.", "The {kw} exceeded my expectations.",
            "The {kw} is not bad at all.", "The {kw} works well."]
HARD_NEG = ["The {kw} gave out within a month.", "Regret buying it because of the {kw}.",
            "The {kw} was a letdown.", "Wouldn't buy again, the {kw} is meh."]
FILLER = ["Bought this for my brother.", "Third one I have purchased.", "Using it daily for a couple of months now.",
          "Got it as a gift for a friend."]

START_TS = 1577836800  # 2020-01-01
SPAN = 4 * 365 * 86400


@dataclass
class SynthData:
    products: List[Product]
    reviews: List[Review]
    truth: Dict[Tuple[str, str], Dict[str, int]]       # (asin, aspect) -> {pos, neg, neu, mentions}
    rev_aspects: Dict[str, Set[str]]                   # review_id -> aspects it truly mentions
    drift: Dict[Tuple[str, str], float]                # (asin, aspect) -> change in P(praise) over time
    rev_stance: Dict[str, Dict[str, int]]              # review_id -> {aspect: true stance}


def _sentence(rng: random.Random, aspect: str, stance: int) -> str:
    kw = rng.choice(ASPECT_NOUNS[aspect])
    hard = rng.random() < 0.15
    if stance > 0:
        tpl = rng.choice(HARD_POS if hard else POS_TPL)
        adj = rng.choice(POS_ADJ)
    elif stance < 0:
        tpl = rng.choice(HARD_NEG if hard else NEG_TPL)
        adj = rng.choice(NEG_ADJ)
    else:
        tpl, adj = rng.choice(NEU_TPL), ""
    return tpl.format(kw=kw, Kw=kw[0].upper() + kw[1:], adj=adj)


def make_synthetic(n_products: int = 30, reviews_range: Tuple[int, int] = (80, 220), seed: int = 7) -> SynthData:
    rng = random.Random(seed)
    aspects = list(ASPECTS)
    products: List[Product] = []
    reviews: List[Review] = []
    truth: Dict[Tuple[str, str], Dict[str, int]] = {}
    rev_aspects: Dict[str, Set[str]] = {}
    drift_map: Dict[Tuple[str, str], float] = {}
    rev_stance: Dict[str, Dict[str, int]] = {}

    for pi in range(n_products):
        asin = f"B{pi:05d}X"
        title = f"{BRANDS[pi % len(BRANDS)]} {NOUNS[(pi * 3) % len(NOUNS)]} X{100 + pi}"
        products.append(Product(asin, title, "Synthetic", round(rng.uniform(15, 300), 2)))
        mentionable = rng.sample(aspects, k=rng.randint(5, 9))      # the rest are NEVER mentioned
        p_pos = {a: rng.choice([0.12, 0.3, 0.5, 0.7, 0.88]) for a in mentionable}
        drift = {a: rng.choice([0.0, 0.0, 0.0, -0.5, 0.5]) for a in mentionable}
        for a in mentionable:
            drift_map[(asin, a)] = drift[a]
            truth[(asin, a)] = {"pos": 0, "neg": 0, "neu": 0, "mentions": 0}
        n = rng.randint(*reviews_range)
        for j in range(n):
            frac = j / max(1, n - 1)
            ts = int(START_TS + frac * SPAN + rng.randint(-20 * 86400, 20 * 86400))
            k = rng.choices([1, 2, 3], [0.5, 0.35, 0.15])[0]
            chosen = rng.sample(mentionable, min(k, len(mentionable)))
            sents, stances = [], []
            rid = f"{asin}-r{j}"
            rev_aspects[rid] = set()
            rev_stance[rid] = {}
            for a in chosen:
                pp = min(0.97, max(0.03, p_pos[a] + drift[a] * (frac - 0.5)))
                r = rng.random()
                stance = 1 if r < pp else (0 if rng.random() < 0.1 else -1)
                sents.append(_sentence(rng, a, stance))
                stances.append(stance)
                key = {1: "pos", -1: "neg", 0: "neu"}[stance]
                truth[(asin, a)][key] += 1
                truth[(asin, a)]["mentions"] += 1
                rev_aspects[rid].add(a)
                rev_stance[rid][a] = stance
            if rng.random() < 0.6:
                sents.insert(rng.randint(0, len(sents)), rng.choice(FILLER))
            mean = sum(stances) / len(stances)
            rating = max(1.0, min(5.0, round(3 + 2 * mean + rng.uniform(-0.6, 0.6))))
            reviews.append(Review(rid, asin, " ".join(sents), "", float(rating),
                                  rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 5, 12, 40]), rng.random() < 0.8, ts))
    return SynthData(products, reviews, truth, rev_aspects, drift_map, rev_stance)


def write_amazon_jsonl(data: SynthData, out_dir: str, name: str = "Synthetic") -> Tuple[str, str]:
    """Write the data in the exact Amazon-2023 file format so the real loader is exercised."""
    os.makedirs(out_dir, exist_ok=True)
    rp = os.path.join(out_dir, f"{name}_reviews.jsonl")
    mp = os.path.join(out_dir, f"{name}_meta.jsonl")
    with open(rp, "w", encoding="utf-8") as f:
        for r in data.reviews:
            f.write(json.dumps({"rating": r.rating, "title": r.title, "text": r.text, "asin": r.asin,
                                "parent_asin": r.asin, "user_id": "U" + r.id, "timestamp": r.ts * 1000,
                                "helpful_vote": r.helpful, "verified_purchase": r.verified}) + "\n")
    with open(mp, "w", encoding="utf-8") as f:
        for p in data.products:
            f.write(json.dumps({"parent_asin": p.asin, "title": p.title, "main_category": p.category,
                                "price": p.price}) + "\n")
    return rp, mp
