"""Evaluation of the 'help me decide' agent (decide.py). Four questions, one report:

  1. Needs: from a shopper's sentence, does it find the right topics and the main one?
  2. Self-check: plant 8 kinds of mistakes into correct answers. How many does the checker catch, and how
     many correct answers does it wrongly flag?
  3. Recommendation quality, FUTURE-REVIEWS TEST: decide using only the older 70% of the candidates' reviews,
     then ask what the newer 30% say about the same topics. Compared with 'highest star rating', 'most
     reviews', 'raw praise share' (no confidence correction) and random. Counted only where the newer reviews
     clearly separate the products (z >= 1.96 on the main topic), so a coin-flip future can't reward luck.
  4. LLM writer (only if a real LLM is set up): how often its first draft breaks the rules, what the self-check
     then did, and whether anything unsupported reached the user.

Scenarios: a product with >= 30 reviews plus its most similar products (by name, and by product type when the
metadata file is given), and 1-2 topics every candidate has >= 10 opinions on. Split into dev/test by a hash
of the product id. Nothing in the agent was tuned on these scenarios; both halves are reported.
"""
from __future__ import annotations

import hashlib
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Dict, List, Optional

from .aspects import ASPECT_NOUNS, ASPECTS
from .decide import (MIN_OPINIONS, Z_CRIT, DecisionAgent, Fact, Need, check_text, rank_products,
                     similar_products, split_sentences, topic_counts, verify_facts, wilson_lower)
from .compare import two_prop_z

PLANTS = ["wrong_number", "swapped_numbers", "fake_quote", "other_product_quote", "false_winner", "wrong_pick",
          "uncited_claim", "tampered_fact"]
PLANT_TEXT = {
    "wrong_number": "a number changed",
    "swapped_numbers": "two products' numbers swapped inside one sentence",
    "fake_quote": "a quote nobody wrote",
    "other_product_quote": "a real quote, but from a different product",
    "false_winner": "'X is clearly better' where the gap is not significant (or the loser named)",
    "wrong_pick": "recommends the runner-up instead of the top-ranked product",
    "uncited_claim": "an extra claim with no source",
    "tampered_fact": "a fact's counts changed (and the text changed to match)",
}


def _split(asin: str) -> str:
    return "test" if int(hashlib.md5(asin.encode()).hexdigest(), 16) % 2 else "dev"


def _phrase(topics: List[str], main: Optional[str], rng: random.Random) -> str:
    n = [rng.choice(ASPECT_NOUNS.get(t, [t])) for t in topics]
    if len(topics) == 1:
        return rng.choice(["I care about the {0}.", "Mostly want good {0}.", "How do they compare on {0}?",
                           "The {0} is what I'm looking at."]).format(n[0])
    if main is None:
        return rng.choice(["Good {0} and {1}.", "I care about {0}, and also {1}."]).format(*n)
    a, b = (n[0], n[1]) if main == topics[0] else (n[1], n[0])
    return rng.choice(["{0} matters most, and {1} too.", "Mainly {0}, but {1} is nice to have."]).format(a, b)


def make_scenarios(corpus, n: int, seed: int = 11, types: Optional[Dict[str, str]] = None, k: int = 3) -> List[dict]:
    rng = random.Random(seed)
    counts = getattr(corpus, "unique_count", None) or Counter(r.asin for r in corpus.reviews)
    prods = sorted(a for a in corpus.products if counts.get(a, 0) >= 30)
    rng.shuffle(prods)
    out = []
    for a in prods:
        others = similar_products(corpus, a, k - 1, types)
        if not others:
            continue
        cands = [a] + others
        ok = [t for t in ASPECTS if all(sum(topic_counts(corpus, x, t)[:2]) >= 2 * MIN_OPINIONS for x in cands)]
        if not ok:
            continue
        m = 2 if len(ok) >= 2 and rng.random() < 0.6 else 1
        topics = rng.sample(ok, m)
        main = rng.choice(topics) if m == 2 and rng.random() < 0.5 else None
        out.append({"anchor": a, "cands": cands, "topics": topics, "main": main,
                    "text": _phrase(topics, main, rng), "split": _split(a)})
        if len(out) == n:
            break
    return out


def gold_needs(sc: dict) -> List[Need]:
    order = sorted(sc["topics"], key=lambda t: t != sc["main"]) if sc["main"] else sc["topics"]
    return [Need(t, 2 if t == sc["main"] else 1) for t in order]


# ------------------------------------------------------------------------------------------ plants
def _sub_once(text: str, old: str, new: str) -> Optional[str]:
    return text.replace(old, new, 1) if old in text else None


def plant(kind: str, d, facts: List[Fact], corpus, rng: random.Random):
    """Returns (text, facts) with one mistake planted, or None if this answer has no place for that mistake."""
    text, lab = d.text, d.labels
    sents = split_sentences(text, list(d.names.values()))
    if kind == "wrong_number":
        cand = [s for s in sents if re.search(r"\d+% positive", s)]
        if not cand:
            return None
        s = rng.choice(cand)
        m = re.search(r"(\d+)% positive", s)
        return _sub_once(text, s, s.replace(m.group(0), f"{int(m.group(1)) + 7}% positive", 1)), facts
    if kind == "swapped_numbers":
        for s in sents:
            parts = s.split(";")
            if len(parts) >= 2 and all(re.search(r"#\d+ \d+% positive", p) for p in parts[:2]):
                l1, l2 = re.search(r"#\d+", parts[0]).group(0), re.search(r"#\d+", parts[1]).group(0)
                swapped = parts[0].replace(l1, "@@", 1).replace("@@", l2) + ";" + \
                    parts[1].replace(l2, "@@", 1).replace("@@", l1) + (";" + ";".join(parts[2:]) if len(parts) > 2 else "")
                return _sub_once(text, s, swapped), facts
        return None
    if kind in ("fake_quote", "other_product_quote"):
        qf = [f for f in facts if f.kind == "quote" and f.data["quote"] in text]
        if not qf:
            return None
        f = rng.choice(qf)
        if kind == "fake_quote":
            new = "Works perfectly and has never needed a repair."
        else:
            own = set(d.labels)
            for _ in range(50):                      # a random short review of some OTHER product
                r = corpus.reviews[rng.randrange(len(corpus.reviews))]
                if r.asin not in own and 20 < len(r.text) < 200 and '"' not in r.text and "\n" not in r.text:
                    break
            else:
                return None
            new = r.text.strip()
        return _sub_once(text, f'"{f.data["quote"]}"', f'"{new}"'), facts
    if kind == "false_winner":
        pick_l = lab[d.pick]
        for s in sents:
            m = re.match(r"On (.+?), the differences between the options are too small to be sure\. ((?:\[F\d+\])+)", s)
            m2 = re.match(r"On (.+?), (#\d+) and (#[\d, #]+?) are too close to call\. ((?:\[F\d+\])+)", s)
            if m:
                other = next(v for k, v in lab.items() if k != d.pick)
                return _sub_once(text, s, f"On {m.group(1)}, {pick_l} is clearly ahead of {other}. {m.group(2)}"), facts
            if m2:
                other = m2.group(3).split(",")[0].strip()
                return _sub_once(text, s, f"On {m2.group(1)}, {m2.group(2)} is clearly ahead of {other}. {m2.group(4)}"), facts
        for s in sents:
            m = re.match(r"On (.+?), (#\d+) is clearly ahead of (#\d+)(.*)", s)
            if m:
                return _sub_once(text, s, f"On {m.group(1)}, {m.group(3)} is clearly ahead of {m.group(2)}{m.group(4)}"), facts
        return None
    if kind == "wrong_pick":
        s = next((x for x in sents if x.startswith("Best match")), None)
        pick, other = lab[d.pick], next(v for k, v in lab.items() if k != d.pick)
        if s is None or f": {pick} " not in s:
            return None
        return _sub_once(text, s, s.replace(f": {pick} ", f": {other} ", 1)), facts
    if kind == "uncited_claim":
        return text + f"\nMost owners say {lab[d.pick]} lasts longer than the others.", facts
    if kind == "tampered_fact":
        tf = [f for f in facts if f.kind == "topic" and f.data["enough"]]
        if not tf:
            return None
        f = rng.choice(tf)
        g = Fact(**{**asdict(f), "data": dict(f.data)})
        g.data["positive"] += 3
        n = g.data["positive"] + g.data["negative"]
        g.data["pct"] = round(100 * g.data["positive"] / n)
        g.numbers = [str(x) for x in (g.data["positive"], g.data["negative"], n, g.data["mentions"], g.data["pct"])]
        old = f"{f.data['pct']}% positive ({f.data['positive']} praise"
        new = f"{g.data['pct']}% positive ({g.data['positive']} praise"
        t2 = _sub_once(text, old, new)
        return (t2, [g if x.id == f.id else x for x in facts]) if t2 else None
    raise ValueError(kind)


# ------------------------------------------------------------------------------------- future test
METHODS = [("agent", "**agent** (Bayesian average praise share on your topics)"),
           ("raw_share", "raw praise share on your topics (no correction for few opinions)"),
           ("wilson", "Wilson lower bound (the first version of the agent)"),
           ("stars", "higher average star rating"), ("popular", "more reviews")]


def _halves(corpus, cands, mode: str, frac: float = 0.7):
    """(past, future) review filters. 'time': older 70% vs newer 30%. 'random': a fixed 50/50 split by review id
    (different reviewers on each side, more data on both)."""
    dup = getattr(corpus, "duplicates", set())
    idxs = [i for a in cands for i in corpus.by_asin.get(a, []) if i not in dup]
    if mode == "time":
        ts = sorted(corpus.reviews[i].ts for i in idxs)
        cut = ts[max(0, int(frac * len(ts)) - 1)]
        return idxs, (lambda i: corpus.reviews[i].ts <= cut), (lambda i: corpus.reviews[i].ts > cut)
    side = lambda i: int(hashlib.md5(corpus.reviews[i].id.encode()).hexdigest(), 16) % 2
    return idxs, (lambda i: side(i) == 0), (lambda i: side(i) == 1)


def future_pairs(corpus, sc: dict, mode: str = "time") -> dict:
    """Every pair of candidates that the held-out reviews CLEARLY separate on the main need (z >= 1.96): does
    each method, using only the other reviews, order the pair the same way? Plus: when the agent says
    'clear pick', do the held-out reviews agree more often than when it says 'close call'?"""
    cands, needs = sc["cands"], gold_needs(sc)
    idxs, past, fut = _halves(corpus, cands, mode)
    pr = {r["asin"]: r for r in rank_products(corpus, cands, needs, past)}
    ratings = defaultdict(list)
    for i in idxs:
        if past(i):
            ratings[corpus.reviews[i].asin].append(corpus.reviews[i].rating)

    def raw(x):
        num = den = 0.0
        for nd in needs:
            p = pr[x]["topics"][nd.topic]
            n = p["positive"] + p["negative"]
            num += nd.weight * (p["positive"] / n if n else 0.0)
            den += nd.weight
        return num / den
    def wil(x):
        num = sum(nd.weight * (wilson_lower(pr[x]["topics"][nd.topic]["positive"],
                                            pr[x]["topics"][nd.topic]["positive"] + pr[x]["topics"][nd.topic]["negative"])
                               if pr[x]["topics"][nd.topic]["enough"] else 0.0) for nd in needs)
        return num / sum(nd.weight for nd in needs)
    score = {"agent": {x: pr[x]["score"] - (0 if pr[x]["evidence"] else 10) for x in cands}, "raw_share": {x: raw(x) for x in cands},
             "wilson": {x: wil(x) for x in cands},
             "stars": {x: (sum(ratings[x]) / len(ratings[x]) if ratings[x] else 0.0) for x in cands},
             "popular": {x: float(len(ratings[x])) for x in cands}}
    t = needs[0].topic
    fc = {x: topic_counts(corpus, x, t, fut)[:2] for x in cands}
    pairs = []
    for i, x in enumerate(cands):
        for y in cands[i + 1:]:
            (px, nx), (py, ny) = fc[x], fc[y]
            if px + nx < MIN_OPINIONS or py + ny < MIN_OPINIONS:
                continue
            z = two_prop_z(px, px + nx, py, py + ny)
            if abs(z) < Z_CRIT:
                continue
            truth = x if z > 0 else y
            row = {"split": sc["split"]}
            for m, _ in METHODS:
                sx, sy = score[m][x], score[m][y]
                row[m] = (x if sx > sy else y if sy > sx else None) == truth
            pairs.append(row)
    # calibration of the agent's own confidence
    order = sorted(cands, key=lambda a: (not pr[a]["evidence"], -pr[a]["score"], -pr[a]["opinions"], a))
    pick, run = order[0], order[1]
    a, b = pr[pick]["topics"][t], pr[run]["topics"][t]
    clear = (a["enough"] and b["enough"] and
             two_prop_z(a["positive"], a["positive"] + a["negative"], b["positive"], b["positive"] + b["negative"]) >= Z_CRIT)
    (pp, pn), (rp, rn) = fc[pick], fc[run]
    held = None
    if pp + pn >= MIN_OPINIONS and rp + rn >= MIN_OPINIONS:
        held = pp / (pp + pn) >= rp / (rp + rn)        # held-out reviews still have the pick at least as good
    return {"pairs": pairs, "confidence": "clear" if clear else "close", "held": held, "split": sc["split"]}


def _ci(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo = wilson_lower(k, n)
    p = k / n
    hi = 1 - wilson_lower(n - k, n)
    return f"{100 * p:.1f}% [{100 * lo:.0f}-{100 * hi:.0f}]"


# ------------------------------------------------------------------------------------------- runner
def run_decide_eval(agent, out_path: str, n: int = 5000, meta: Optional[str] = None, n_llm: int = 40,
                    seed: int = 11, llm_pause_s: float = 3.0) -> dict:
    from .catalog import load_product_types
    corpus = agent.corpus
    types = load_product_types(meta) if meta else {}
    t0 = time.time()
    scen = make_scenarios(corpus, n, seed, types)
    rng = random.Random(seed)
    tmpl = DecisionAgent(corpus, None, agent.cfg, types)          # template writer: the checker's ground truth

    # 1. needs
    parse = {"dev": [0, 0, 0], "test": [0, 0, 0]}                 # topics right, main right, total
    # 2. checker
    clean_flagged, clean_total = 0, 0
    free_flagged, free_total = 0, 0
    caught = {k: [0, 0] for k in PLANTS}
    flagged_by = defaultdict(Counter)
    latencies = []
    for sc in scen:
        trace: List[str] = []
        got = tmpl.parse_needs(sc["text"], trace)
        p = parse[sc["split"]]
        p[2] += 1
        p[0] += {g.topic for g in got} == set(sc["topics"])
        mains = [g.topic for g in got if g.weight == 2]
        p[1] += (mains == [sc["main"]]) if sc["main"] else (not mains)

        dt = tmpl.decide(sc["text"], asins=sc["cands"])          # needs read from the sentence, like a real user
        if dt.pick is not None:
            ft = [Fact(**f) for f in dt.facts]
            free_total += 1
            free_flagged += bool(check_text(dt.text, ft, dt.pick, dt.labels, dt.names) or verify_facts(corpus, ft))
        d = tmpl.decide(sc["text"], asins=sc["cands"], needs=gold_needs(sc))
        latencies.append(d.latency_ms)
        if d.pick is None:
            continue
        facts = [Fact(**f) for f in d.facts]
        clean_total += 1
        if check_text(d.text, facts, d.pick, d.labels, d.names) or verify_facts(corpus, facts):
            clean_flagged += 1
        for kind in PLANTS:
            res = plant(kind, d, facts, corpus, rng)
            if not res or res[0] is None:
                continue
            text, fx = res
            probs = check_text(text, fx, d.pick, d.labels, d.names)
            fprobs = verify_facts(corpus, fx)
            caught[kind][1] += 1
            if probs or fprobs:
                caught[kind][0] += 1
                for pr in probs:
                    flagged_by[kind][pr["problem"].split(":")[0]] += 1
                if fprobs:
                    flagged_by[kind]["fact recomputed from reviews does not match"] += 1

    # 3. held-out reviews (time split and random split)
    fut = {m: [future_pairs(corpus, sc, m) for sc in scen] for m in ("time", "random")}

    # 4. LLM writer
    llm_rows, llm_errors = [], 0
    if agent.tiers and DecisionAgent(corpus, agent.tiers.get("large"), agent.cfg, types).llm is not None:
        writer = DecisionAgent(corpus, agent.tiers.get("large"), agent.cfg, types)
        llm_errors = 0
        for k_, sc in enumerate(scen[:n_llm]):
            if k_:
                time.sleep(llm_pause_s)                      # free tiers limit requests per minute
            d = writer.decide(sc["text"], asins=sc["cands"], needs=gold_needs(sc))
            if d.pick is None:
                continue
            if d.check.get("llm_error"):                     # provider failed: not a self-check result, leave it out
                llm_errors += 1
                continue
            facts = [Fact(**f) for f in d.facts]
            titles = {a: corpus.products[a].title for a in d.labels}
            final = check_text(d.text, facts, d.pick, d.labels, d.names, titles)
            llm_rows.append({"writer": d.writer, "attempts": d.check.get("attempts", 0),
                             "first_bad": len({p["sentence"] for p in d.check.get("first_problems", [])}),
                             "first_sents": d.check.get("first_sentences", 0),
                             "first_types": [p["problem"].split(":")[0] for p in d.check.get("first_problems", [])],
                             "final_bad": len(final), "removed": d.check.get("removed_sentences", 0)})

    # ---- report
    L = ["# 'Help me decide' agent: evaluation", "",
         f"{len(scen)} scenarios ({sum(s['split'] == 'dev' for s in scen)} dev / {sum(s['split'] == 'test' for s in scen)} test), "
         f"{sum(len(s['cands']) for s in scen) / max(1, len(scen)):.1f} candidates each"
         + (", same product type (metadata)" if types else ", same kind by product name") + f". Runtime {time.time() - t0:.0f}s.", "",
         "## 1. Understanding the needs (topic words, no LLM)", "",
         "| split | topics exactly right | main need right | n |", "|---|---|---|---|"]
    for sp in ("dev", "test"):
        a, b, c = parse[sp]
        L.append(f"| {sp} | {_ci(a, c)} | {_ci(b, c)} | {c} |")
    L += ["", "Note: these sentences are built from the topic words, so this is an upper bound for plain phrasing; "
          "paraphrases (\"barely makes a sound\") are what the optional LLM step is for.", "",
          "## 2. Self-check: planted mistakes", "",
          f"Correct answers wrongly flagged: **{clean_flagged} / {clean_total}** (needs given), "
          f"**{free_flagged} / {free_total}** (needs read from the shopper's sentence)", "",
          "Note: the planted mistakes were designed alongside the checker, so 100% here shows the rules work as "
          "intended; the real-world test of the self-check is part 4 (real LLM drafts).", "",
          "| planted mistake | caught | flagged as |", "|---|---|---|"]
    for k in PLANTS:
        c, t = caught[k]
        how = "; ".join(f"{w} ({n})" for w, n in flagged_by[k].most_common(2))
        L.append(f"| {PLANT_TEXT[k]} | {c} / {t} ({_ci(c, t) if t else '-'}) | {how} |")
    L += ["", "## 3. Recommendation quality: held-out reviews", "",
          "For each pair of candidates that the held-out reviews CLEARLY separate on the main need (z >= 1.96), does the "
          "method, using only the other reviews, put them in the same order? Two splits: **time** (decide with the older "
          "70%, check with the newer 30%: the realistic one) and **random** (a fixed 50/50 split by review: more data).", ""]
    for m in ("time", "random"):
        pairs = [p for c in fut[m] for p in c["pairs"]]
        L += [f"**{m} split**: {len(pairs)} clearly separated pairs", "", "| method | dev | test | all |", "|---|---|---|---|"]
        for key, name in METHODS:
            cells = []
            for sp in ("dev", "test", None):
                rows = [p for p in pairs if sp is None or p["split"] == sp]
                cells.append(_ci(sum(p[key] for p in rows), len(rows)))
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L += ["| coin flip | | | 50% |", ""]
    L += ["**Is the agent's confidence reliable?** It says *clear pick* only when its pick beats the runner-up "
          "significantly on the main need; otherwise *close call*. How often do the held-out reviews still have the pick "
          "at least as good as the runner-up?", "", "| split | clear picks | held up | close calls | held up |", "|---|---|---|---|---|"]
    for m in ("time", "random"):
        cs = [c for c in fut[m] if c["held"] is not None]
        cl = [c for c in cs if c["confidence"] == "clear"]
        co = [c for c in cs if c["confidence"] == "close"]
        L.append(f"| {m} | {len(cl)} | {_ci(sum(c['held'] for c in cl), len(cl))} | {len(co)} | "
                 f"{_ci(sum(c['held'] for c in co), len(co))} |")
    allclear = [c for c in fut["random"] if c["confidence"] == "clear"]
    L += ["", f"Share of scenarios where the agent can call a clear pick: {len(allclear)}/{len(fut['random'])}. "
          "Similar products are usually too close for reviews to separate, which is why the agent says so instead of "
          "over-claiming.", "",
          "Brackets: 95% confidence interval. The held-out side is measured with the same opinion tagger, so this checks "
          "whether opinions on your topics are stable enough to predict, not absolute product quality.", ""]
    L += ["## 4. LLM writer and the self-check", ""]
    if not llm_rows and llm_errors:
        L.append(f"An LLM is set up but all {llm_errors} calls failed (key, model name or rate limit); check the trace "
                 "of one answer with `python -m reviewqa decide`.")
    elif not llm_rows:
        L.append("No LLM set up (set GROQ_API_KEY or REVIEWQA_LLM_BASE_URL + REVIEWQA_LLM_MODEL), so this part was skipped. "
                 "Without an LLM every answer is the template, which passes the check by construction.")
    else:
        nr = len(llm_rows)
        bad_first = sum(1 for r in llm_rows if r["first_bad"])
        sents = sum(r["first_sents"] for r in llm_rows)
        bad_s = sum(r["first_bad"] for r in llm_rows)
        types_c = Counter(t for r in llm_rows for t in r["first_types"])
        w = Counter(r["writer"] for r in llm_rows)
        L += [f"{nr} answers written by the LLM" + (f" ({llm_errors} more skipped because the provider failed or "
                                                      f"rate-limited, which is not a self-check result)" if llm_errors else "") + ".", "",
              "| | without self-check (first draft) | with self-check (what the user sees) |", "|---|---|---|",
              f"| answers with at least one unsupported sentence | {bad_first} / {nr} ({100 * bad_first / nr:.0f}%) | "
              f"{sum(1 for r in llm_rows if r['final_bad'])} / {nr} |",
              f"| unsupported sentences | {bad_s} / {sents} ({100 * bad_s / max(1, sents):.1f}%) | "
              f"{sum(r['final_bad'] for r in llm_rows)} |", "",
              "What the self-check did: " + ", ".join(f"{k}: {v}" for k, v in w.items()) +
              f"; needed a second attempt: {sum(1 for r in llm_rows if r['attempts'] > 1)}; sentences removed: "
              f"{sum(r['removed'] for r in llm_rows)}.", "",
              "Most common problems in first drafts: " + (", ".join(f"{k} ({v})" for k, v in types_c.most_common(5)) or "none")]
    L += ["", "## 5. Example answers (exactly what a user would see, minus the [F] source markers)", ""]
    shown = 0
    for sc in scen:
        if sc["split"] != "test" or shown == 5:
            continue
        d = tmpl.decide(sc["text"], asins=sc["cands"])          # needs read from the sentence, like a real user
        if d.pick is None:
            continue
        shown += 1
        clean = re.sub(r"\s*\[F\d+\](\s*\[F\d+\])*", "", d.text)
        L += [f"**Shopper:** {sc['text']}", "", "```", clean, "```", ""]
    lat = sorted(latencies)
    if lat:
        L += ["", f"Template decision time: median {lat[len(lat) // 2]:.0f} ms, p95 {lat[int(0.95 * (len(lat) - 1))]:.0f} ms."]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    summary = {"scenarios": len(scen), "clean_flagged": f"{clean_flagged}/{clean_total}",
               "free_text_flagged": f"{free_flagged}/{free_total}",
               "caught": {k: f"{c}/{t}" for k, (c, t) in caught.items()},
               "heldout": {m: {k: f"{sum(p[k] for c in fut[m] for p in c['pairs'])}/{sum(len(c['pairs']) for c in fut[m])}"
                               for k, _ in METHODS} for m in fut},
               "llm_answers": len(llm_rows), "report": out_path}
    return {"summary": summary, "scenarios": scen, "future": fut, "llm": llm_rows}
