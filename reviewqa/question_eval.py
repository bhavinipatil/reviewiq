"""Measure the QUESTION side: does each question go to the right topics and the right answer type?

Gold file: data/question_eval.jsonl, one {"q", "topics", "kind", "split"} per line, written before any
measuring. kind: opinion | detail | none | overview_neg | overview_pos. Tune only on split=dev; report
split=test once at the end.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import List

from .agent import question_kind
from .aspects import overview_intent, question_topics

GOLD_ROUTE = {"opinion": "summary", "detail": "freeform", "none": "freeform",
              "overview_neg": "overview_neg", "overview_pos": "overview_pos", "overview_both": "overview_both"}


def evaluate_questions(path: str, split: str = "dev", tagger=None, show: bool = True) -> dict:
    def topics_fn(q: str) -> List[str]:              # same rule as Corpus.question_aspects
        found = question_topics(q)
        if not found and tagger is not None and not overview_intent(q):
            found = list(tagger.tag_sentences([q])[0])
        return found

    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if split == "all" or r["split"] == split]
    topic_ok = route_ok = both_ok = 0
    tp = fp = fn = 0
    errors = []
    by_kind = Counter(); by_kind_ok = Counter()
    for r in rows:
        pred = topics_fn(r["q"])
        gold = r["topics"]
        route = question_kind(pred, r["q"])
        # topics only matter when the answer is a per-topic summary
        r_ok = route == GOLD_ROUTE[r["kind"]]
        t_ok = (set(pred) == set(gold)) if GOLD_ROUTE[r["kind"]] == "summary" else True
        ok = r_ok and t_ok
        topic_ok += t_ok; route_ok += r_ok; both_ok += ok
        by_kind[r["kind"]] += 1; by_kind_ok[r["kind"]] += ok
        if GOLD_ROUTE[r["kind"]] == "summary":
            tp += len(set(pred) & set(gold)); fp += len(set(pred) - set(gold)); fn += len(set(gold) - set(pred))
        if not ok:
            errors.append((r["q"], gold, r["kind"], pred, route))
    n = len(rows)
    res = {"split": split, "n": n, "correct": round(both_ok / n, 3), "route_acc": round(route_ok / n, 3),
           "topic_p": round(tp / max(1, tp + fp), 3), "topic_r": round(tp / max(1, tp + fn), 3),
           "by_kind": {k: f"{by_kind_ok[k]}/{by_kind[k]}" for k in sorted(by_kind)}}
    if show:
        print(json.dumps(res, indent=1))
        for q, g, k, p, rt in errors:
            print(f"  WRONG: {q!r:50} want {k}:{g}  got {rt}:{p}")
    res["errors"] = errors
    return res


def evaluate_followups(path: str, split: str = "dev", show: bool = True) -> dict:
    """Second turn of a conversation: is the product carried, are the topics carried only when they should
    be, and does the question go to the right answer type?"""
    from .session import resolve_followup
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if split == "all" or r["split"] == split]
    ok_n = 0
    errors = []
    for r in rows:
        state = {"asin": "P1", "topics": r["prev_topics"]} if r["prev_topics"] else {"asin": "P1", "topics": []}
        named = "P2" if r["other_product"] else None
        own = question_topics(r["q"])
        asin, topics, _ = resolve_followup(r["q"], state, named, own)
        route = question_kind(topics, r["q"])
        want_asin = "P2" if r["other_product"] else "P1"
        ok = asin == want_asin and set(topics) == set(r["topics"]) and route == GOLD_ROUTE[r["kind"]]
        ok_n += ok
        if not ok:
            errors.append((r["q"], r["prev_topics"], r["other_product"], r["topics"], r["kind"], asin, topics, route))
    res = {"split": split, "n": len(rows), "correct": round(ok_n / max(1, len(rows)), 3)}
    if show:
        print(json.dumps(res))
        for e in errors:
            print(f"  WRONG: {e[0]!r} prev={e[1]} other_product={e[2]} want {e[4]}:{e[3]}  got {e[7]}:{e[6]} asin={e[5]}")
    res["errors"] = errors
    return res
