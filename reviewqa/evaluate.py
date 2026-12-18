"""Evaluation: every number in the README comes from this script, not from memory.

Runs on synthetic data WITH ground truth (so the counting logic can be checked exactly) and prints
a markdown report. On real Amazon data there is no ground truth for opinion counts, so use the
`real` mode, which reports only the objective metrics: citation validity, cache behaviour, cost,
latency and abstention.
"""
from __future__ import annotations

import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np

from .aggregate import summarize_aspect, verdict_from_counts
from .agent import ProductQAAgent
from .aspects import ASPECT_NOUNS
from .cache import SemanticCache
from .config import Config
from .corpus import Corpus
from .embeddings import get_embedder
from .llm import FallbackChain, FlakyLLM, build_tiers
from .metrics import MetricsLog
from .retrieval import tokenize
from .router import Router
from .synth import SynthData, make_synthetic

OPINION_TEMPLATES = [
    "How is the {n} on the {t}?", "Is the {n} good on the {t}?", "What do people say about the {n} of the {t}?",
    "Any problems with the {n} on the {t}?", "Are reviewers happy with the {n} of the {t}?",
    "Tell me about the {n} on the {t}.", "{t}: how good is the {n}?", "Do buyers complain about the {n} of the {t}?",
]
DETAIL_TEMPLATES = [
    "Does the {t} come with a spare {n} cable?", "Is the {n} of the {t} compatible with older models?",
    "How long does the {n} of the {t} take, in hours?",
]


def _md(headers: List[str], rows: List[List]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _true_verdict(t: Dict[str, int], cfg: Config) -> str:
    pos, neg = t["pos"], t["neg"]
    return verdict_from_counts(pos, neg, t["mentions"], pos / (pos + neg) if pos + neg else None, cfg)


def _strip(q: str, title: str) -> str:
    tt = set(tokenize(title))
    return " ".join(w for w in tokenize(q) if w not in tt)


# --------------------------------------------------------------------------- A. retrieval
def eval_retrieval(data: SynthData, corpus: Corpus, rng: random.Random) -> str:
    pairs = [(a, asp) for (a, asp), t in data.truth.items() if t["mentions"] >= 10]
    res = {m: [] for m in ("bm25", "dense", "hybrid")}
    for asin, asp in pairs:
        noun = rng.choice(ASPECT_NOUNS[asp])       # the question may use a different noun than the reviews
        q = f"how is the {noun}"
        relevant = {i for i in corpus.by_asin[asin] if asp in data.rev_aspects[corpus.reviews[i].id]}
        for m in res:
            hits = corpus.review_index.search(q, group=asin, k=5, mode=m)
            res[m].append(sum(1 for h in hits if h.idx in relevant) / 5)
    rows = [[m, f"{np.mean(v):.3f}"] for m, v in res.items()]
    return _md(["retrieval mode", "precision@5 (share of top-5 reviews that really mention the aspect)"], rows) + \
        f"\n\n{len(pairs)} product/aspect questions. NOTE: the offline hashing embedder is lexical, so " \
        f"'dense' cannot show its real advantage on paraphrases here; rerun with a sentence-transformer."


# --------------------------------------------------------------------------- B. opinion accuracy
def eval_opinion(data: SynthData, corpus: Corpus, cfg: Config, rng: random.Random) -> str:
    rows_agg, rows_naive = [], []
    found = truth_total = 0
    stance_ok = stance_n = 0
    for (asin, asp), t in data.truth.items():
        if t["mentions"] < 3:
            continue
        tv = _true_verdict(t, cfg)
        true_share = t["pos"] / (t["pos"] + t["neg"]) if t["pos"] + t["neg"] else 0.5
        s = summarize_aspect(corpus, asin, asp, cfg)
        a_share = s.positive / (s.positive + s.negative) if s.positive + s.negative else 0.5
        rows_agg.append((s.verdict == tv, abs(a_share - true_share)))
        found += s.mentions
        truth_total += t["mentions"]
        for ridx, stance, _ in corpus.aspect_index[asin][asp]:
            ts = data.rev_stance[corpus.reviews[ridx].id].get(asp)
            if ts is not None:
                stance_n += 1
                stance_ok += int(ts == stance)
        # naive top-5 RAG: only the 5 retrieved reviews are looked at
        q = f"how is the {rng.choice(ASPECT_NOUNS[asp])}"
        hits = corpus.review_index.search(q, group=asin, k=5, mode="hybrid")
        pos = neg = men = 0
        for h in hits:
            m = corpus.annotations[h.idx].get(asp)
            if m:
                men += 1
                pos += m.stance > 0
                neg += m.stance < 0
        n_share = pos / (pos + neg) if pos + neg else None
        nv = verdict_from_counts(pos, neg, men, n_share, Config(min_mentions=1))
        rows_naive.append((nv == tv, abs((n_share if n_share is not None else 0.5) - true_share)))
    n = len(rows_agg)
    table = _md(["system", "verdict accuracy", "mean abs error of % praise"], [
        ["naive top-5 RAG (same classifier)", f"{100 * np.mean([r[0] for r in rows_naive]):.1f}%",
         f"{np.mean([r[1] for r in rows_naive]):.3f}"],
        ["ReviewIQ (counts every mention)", f"{100 * np.mean([r[0] for r in rows_agg]):.1f}%",
         f"{np.mean([r[1] for r in rows_agg]):.3f}"],
    ])
    return (table + f"\n\n{n} product/aspect pairs. Classifier mention recall: {100 * found / truth_total:.1f}%. "
            f"Stance accuracy on detected mentions: {100 * stance_ok / stance_n:.1f}%. "
            f"(Both systems use the SAME rule-based classifier, so the gap isolates the aggregation design. "
            f"The synthetic reviews include ~15% phrases the classifier is not built for.)")


# --------------------------------------------------------------------------- C. abstention + trend
def eval_abstain_and_trend(data: SynthData, corpus: Corpus, cfg: Config) -> str:
    from .aspects import ASPECTS
    never = [(a.asin, asp) for a in data.products for asp in ASPECTS if data.truth.get((a.asin, asp), {"mentions": 0})["mentions"] == 0]
    wrong = sum(1 for asin, asp in never if summarize_aspect(corpus, asin, asp, cfg).verdict != "not_covered")
    drifting = [(k, d) for k, d in data.drift.items() if abs(d) >= 0.5 and data.truth[k]["mentions"] >= 20]
    steady = [k for k, d in data.drift.items() if d == 0 and data.truth[k]["mentions"] >= 20]
    flagged = right = 0
    for (asin, asp), d in drifting:
        tr = summarize_aspect(corpus, asin, asp, cfg).trend
        if tr:
            flagged += 1
            # drift < 0 means praise falls over time -> more complaints recently
            right += int(("more complaints" in tr) == (d < 0))
    false_alarms = sum(1 for asin, asp in steady if summarize_aspect(corpus, asin, asp, cfg).trend)
    return (f"- Never-mentioned aspects: {len(never)} product/aspect pairs, wrongly answered: **{wrong}** "
            f"({100 * wrong / max(1, len(never)):.1f}%). The agent says 'not covered' instead of guessing.\n"
            f"- Trend detection on {len(drifting)} products whose opinion truly drifted: flagged **{flagged}** "
            f"(recall {100 * flagged / max(1, len(drifting)):.0f}%), right direction on **{right}** of those "
            f"(precision {100 * right / max(1, flagged):.0f}%).\n"
            f"- False trend alarms on {len(steady)} products with no real drift: **{false_alarms}** "
            f"({100 * false_alarms / max(1, len(steady)):.0f}%).")


# --------------------------------------------------------------------------- D. citations
def eval_citations(data: SynthData, corpus: Corpus, cfg: Config, rng: random.Random) -> str:
    agent = ProductQAAgent(corpus, None, None, metrics=None, cfg=cfg)
    total = valid = 0
    pairs = [(a, asp) for (a, asp), t in data.truth.items() if t["mentions"] >= 3]
    for asin, asp in pairs:
        ans = agent.ask(f"How is the {rng.choice(ASPECT_NOUNS[asp])} on the {corpus.products[asin].title}?")
        for c in ans.citations:
            total += 1
            valid += int(corpus.verify_quote(c["review_id"], c["quote"]))
    liar = FlakyLLM("liar", text="Exactly 9999 reviewers love it [99].")
    ag2 = ProductQAAgent(corpus, None, {"small": FallbackChain([liar]), "large": FallbackChain([liar])},
                         metrics=None, cfg=cfg)
    rejected = answered = 0
    for asin, asp in pairs[:100]:
        ans = ag2.ask(f"How is the {rng.choice(ASPECT_NOUNS[asp])} on the {corpus.products[asin].title}?")
        answered += 1
        rejected += int("9999" not in ans.text)
    return (f"- Citations shown to users that are verbatim review quotes: **{valid}/{total}** "
            f"({100 * valid / max(1, total):.1f}%).\n"
            f"- Fabricated LLM answers (invented number + citation) caught by the validator and replaced by the "
            f"grounded draft: **{rejected}/{answered}**.")


# --------------------------------------------------------------------------- E. cache threshold sweep
def eval_cache_threshold(data: SynthData, corpus: Corpus, rng: random.Random) -> Tuple[str, float]:
    emb = corpus.embedder
    pos_pairs, neg_pairs = [], []
    for (asin, asp), t in data.truth.items():
        if t["mentions"] < 3:
            continue
        title = corpus.products[asin].title
        n1, n2 = rng.choice(ASPECT_NOUNS[asp]), rng.choice(ASPECT_NOUNS[asp])
        t1, t2 = rng.sample(OPINION_TEMPLATES, 2)
        d1 = rng.choice(DETAIL_TEMPLATES)
        d2 = rng.choice([d for d in DETAIL_TEMPLATES if d != d1])
        o1, o2 = _strip(t1.format(n=n1, t=title), title), _strip(t2.format(n=n2, t=title), title)
        pos_pairs.append((o1, o2))                                             # paraphrase: should hit
        neg_pairs.append((o1, _strip(d1.format(n=n1, t=title), title)))        # opinion vs detail: must NOT hit
        neg_pairs.append((_strip(d1.format(n=n1, t=title), title), _strip(d2.format(n=n1, t=title), title)))

    def sims(pairs):
        a = emb.encode([p[0] for p in pairs])
        b = emb.encode([p[1] for p in pairs])
        return (a * b).sum(1)

    ps, ns = sims(pos_pairs), sims(neg_pairs)
    rows, best = [], 0.95
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        hit, false = float((ps >= thr).mean()), float((ns >= thr).mean())
        rows.append([thr, f"{100 * hit:.1f}%", f"{100 * false:.1f}%"])
    ok = [r for r in rows if float(r[2].rstrip('%')) <= 2.0]
    best = float(ok[0][0]) if ok else 0.95
    return (_md(["threshold", "paraphrases served from cache", "wrong answers served (different intent)"], rows) +
            f"\n\n{len(pos_pairs)} paraphrase pairs, {len(neg_pairs)} near-miss pairs. Lowest threshold with "
            f"<=2% wrong answers: **{best}**."), best


# --------------------------------------------------------------------------- F. cost / cache / latency replay
def make_workload(data: SynthData, corpus: Corpus, n: int, rng: random.Random):
    pairs = [(a, asp) for (a, asp), t in data.truth.items() if t["mentions"] >= 3]
    rng.shuffle(pairs)
    weights = [1 / (i + 1) ** 1.1 for i in range(len(pairs))]          # a few popular products get most questions
    items = []
    for _ in range(n):
        asin, asp = rng.choices(pairs, weights)[0]
        title, noun = corpus.products[asin].title, rng.choice(ASPECT_NOUNS[asp])
        tpl = rng.choice(DETAIL_TEMPLATES) if rng.random() < 0.10 else rng.choice(OPINION_TEMPLATES)
        items.append((tpl.format(n=noun, t=title), asin))
    return items


def run_config(corpus: Corpus, items, cache_on: bool, always_large: bool, cfg: Config, thr: float) -> dict:
    cache = SemanticCache(corpus.embedder, cfg.cache_threshold, thr, corpus_version=corpus.version) if cache_on else None
    agent = ProductQAAgent(corpus, cache, build_tiers(offline=True), Router(0) if always_large else Router(),
                           MetricsLog(), cfg)
    for q, asin in items:
        agent.ask(q, asin=asin)
    s = agent.metrics.summary()
    s["cache_exact"] = cache.stats["exact"] if cache else 0
    s["cache_semantic"] = cache.stats["semantic"] if cache else 0
    return s


def eval_replay(data: SynthData, corpus: Corpus, cfg: Config, rng: random.Random, n: int, thr: float) -> str:
    items = make_workload(data, corpus, n, rng)
    base = run_config(corpus, items, False, True, cfg, thr)
    route = run_config(corpus, items, False, False, cfg, thr)
    full = run_config(corpus, items, True, False, cfg, thr)
    ref = base["total_cost"]
    row = lambda name, s: [name, f"{s['cost_per_1k_questions']:.4f}", f"{100 * (ref - s['total_cost']) / ref:.1f}%",
                           f"{100 * s['cache_hit_rate']:.1f}%", f"{s['cache_exact']} / {s['cache_semantic']}",
                           s["latency_p50_ms"], s["latency_p95_ms"], f"{s['abstain_rate'] * 100:.1f}%"]
    table = _md(["configuration", "cost / 1k questions (sim $)", "saving vs always-large", "cache hit rate",
                 "hits: exact / semantic", "p50 ms", "p95 ms", "abstain rate"],
                [row("always large model, no cache", base), row("+ cost-aware router", route),
                 row("+ semantic cache (router on)", full)])
    return (table + f"\n\n{n} questions, Zipf-distributed over products, 10% detail questions. With the offline "
            f"hashing embedder most cache hits are exact repeats of a normalised question; true paraphrase hits "
            f"need a sentence-transformer. Cost is SIMULATED "
            f"from token counts and the placeholder prices in config/pricing.json (the small/large price gap "
            f"drives the router saving); latency is pipeline-only "
            f"(retrieval + aggregation, no network). Quality is identical across rows here because the offline "
            f"'model' returns the grounded draft; measure the real quality change with an LLM judge on real runs.")


# --------------------------------------------------------------------------- driver
def run_eval(n_products: int = 30, seed: int = 7, embedder: str = "hash", n_replay: int = 2000,
             out_dir: str = "results") -> str:
    rng = random.Random(seed)
    cfg = Config()
    t0 = time.time()
    data = make_synthetic(n_products, (80, 220), seed)
    corpus = Corpus(data.products, data.reviews, get_embedder(embedder), cfg)
    sections = []
    sections.append(("1. Retrieval modes", eval_retrieval(data, corpus, rng)))
    sections.append(("2. Opinion accuracy: counting every mention vs top-5 RAG", eval_opinion(data, corpus, cfg, rng)))
    sections.append(("3. Abstention and trend", eval_abstain_and_trend(data, corpus, cfg)))
    sections.append(("4. Citation validity", eval_citations(data, corpus, cfg, rng)))
    thr_md, thr = eval_cache_threshold(data, corpus, rng)
    sections.append(("5. Semantic cache threshold", thr_md))
    sections.append(("6. Cost, cache and latency on a replayed workload", eval_replay(data, corpus, cfg, rng, n_replay, thr)))
    head = (f"# ReviewIQ evaluation (synthetic data with ground truth)\n\n"
            f"- products: {len(data.products)}, reviews: {len(data.reviews)}, embedder: `{corpus.embedder.name}`, "
            f"seed: {seed}\n- **These numbers test the logic. They are NOT results on real Amazon reviews and must "
            f"not be quoted as such.** Quality numbers on real reviews come from the real-index evaluations.\n")
    md = head + "\n" + "\n\n".join(f"## {t}\n\n{b}" for t, b in sections) + f"\n\n_Generated in {time.time() - t0:.1f}s._\n"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


# --------------------------------------------------------------------------- real data (no ground truth)
def run_real_eval(index_path: str, n_questions: int = 500, seed: int = 7, out_dir: str = "results",
                  cache_threshold: float = 0.7) -> str:
    """Objective metrics on your real index: citation validity, abstention, cache, cost, latency.
    Opinion-count accuracy needs labels: label ~100 product/aspect pairs by hand or with an LLM judge."""
    rng = random.Random(seed)
    cfg = Config()
    corpus = Corpus.load(index_path)
    from .aspects import ASPECTS
    items = []
    pool = [(asin, asp) for asin in corpus.aspect_index for asp in corpus.aspect_index[asin]
            if len(corpus.aspect_index[asin][asp]) >= 3]
    never = [(asin, asp) for asin in list(corpus.products)[:200] for asp in ASPECTS
             if len(corpus.aspect_index[asin].get(asp, [])) == 0]
    rng.shuffle(pool)
    weights = [1 / (i + 1) ** 1.1 for i in range(len(pool))]
    for _ in range(n_questions):
        asin, asp = rng.choices(pool, weights)[0]
        tpl = rng.choice(DETAIL_TEMPLATES) if rng.random() < 0.10 else rng.choice(OPINION_TEMPLATES)
        items.append((tpl.format(n=rng.choice(ASPECT_NOUNS[asp]), t=corpus.products[asin].title), asin))
    base = run_config(corpus, items, False, True, cfg, cache_threshold)
    full = run_config(corpus, items, True, False, cfg, cache_threshold)
    agent = ProductQAAgent(corpus, None, None, metrics=None, cfg=cfg)
    total = valid = 0
    for q, asin in items[:200]:
        for c in agent.ask(q, asin=asin).citations:
            total += 1
            valid += int(corpus.verify_quote(c["review_id"], c["quote"]))
    wrong = sum(1 for asin, asp in rng.sample(never, min(200, len(never)))
                if summarize_aspect(corpus, asin, asp, cfg).verdict != "not_covered") if never else 0
    ref = base["total_cost"] or 1e-12
    md = (f"# ReviewIQ evaluation on real data\n\nproducts: {len(corpus.products)}, reviews: {len(corpus.reviews)}, "
          f"embedder: `{corpus.embedder.name}`\n\n- citations verbatim: {valid}/{total}\n"
          f"- never-mentioned aspects wrongly answered: {wrong}\n"
          f"- cache hit rate: {100 * full['cache_hit_rate']:.1f}%, p50/p95 latency: {full['latency_p50_ms']}/"
          f"{full['latency_p95_ms']} ms\n- cost saving vs always-large (router + cache): "
          f"{100 * (ref - full['total_cost']) / ref:.1f}% (cost is simulated unless API keys were set)\n")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_real.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md
