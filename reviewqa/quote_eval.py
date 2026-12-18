"""Are the quotes we show really about the topic? Measured on labelled sentences (dev for checking the method,
gold for the final number), not on a few hand-picked answers.

For every labelled sentence that the index's tagger filed under a topic, the gold labels say whether that topic
is really in the sentence. We then ask: if quotes are ordered (a) by helpful-vote weight, as before, or (b) by
similarity to real user questions about that topic, how often are the top quotes truly on-topic?
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Dict, List

import numpy as np


def _auc(scores: List[float], labels: List[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate_quotes(corpus, labelled_path: str, questions_path: str = "data/question_eval.jsonl",
                    k: int = 2, show: bool = True) -> dict:
    qs: Dict[str, List[str]] = defaultdict(list)
    for line in open(questions_path, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] == "opinion" and len(r["topics"]) == 1:
            qs[r["topics"][0]].append(r["q"])
    items = []           # (topic, sentence, correct, weight)
    found = 0
    rows = [json.loads(l) for l in open(labelled_path, encoding="utf-8") if l.strip()]
    for r in rows:
        rid = r["id"].split("#")[0]
        i = corpus.rid_to_idx.get(rid)
        if i is None:
            continue
        sent = r["sentence"].strip()
        rev = corpus.reviews[i]
        w = (1.0 + math.log1p(rev.helpful)) * (1.25 if rev.verified else 1.0)
        hit = False
        for a, m in corpus.annotations[i].items():
            if m.quote.strip() == sent:
                hit = True
                if a in qs:
                    items.append((a, sent, int(a in r["labels"]), w))
        found += hit
    by_topic = defaultdict(list)
    for it in items:
        by_topic[it[0]].append(it)
    sims = {}
    for a, its in by_topic.items():
        vecs = corpus.embedder.encode(qs[a] + [it[1] for it in its])
        q, m = vecs[:len(qs[a])], vecs[len(qs[a]):]
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        mn = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
        s = (mn @ qn.T).mean(axis=1)            # average similarity to the real questions about this topic
        for it, v in zip(its, s):
            sims[(a, it[1])] = float(v)
    labels = [it[2] for it in items]
    res = {"labelled_sentences": len(rows), "in_index_and_tagged": found, "quote_topic_pairs": len(items),
           "already_on_topic": round(sum(labels) / max(1, len(labels)), 3),
           "auc_by_weight": round(_auc([it[3] for it in items], labels), 3),
           "auc_by_relevance": round(_auc([sims[(it[0], it[1])] for it in items], labels), 3)}
    pk_w, pk_s, n_t = [], [], 0
    for a, its in by_topic.items():
        if len(its) < k + 2 or all(it[2] for it in its):
            continue                              # only topics where ordering can make a difference
        n_t += 1
        top_w = sorted(its, key=lambda it: -it[3])[:k]
        top_s = sorted(its, key=lambda it: -sims[(a, it[1])])[:k]
        pk_w.append(sum(it[2] for it in top_w) / k)
        pk_s.append(sum(it[2] for it in top_s) / k)
    res.update({f"topics_compared": n_t, f"top{k}_on_topic_by_weight": round(float(np.mean(pk_w)), 3) if pk_w else None,
                f"top{k}_on_topic_by_relevance": round(float(np.mean(pk_s)), 3) if pk_s else None})
    # Would hiding low-relevance quotes from the 'more reviews' list remove mostly off-topic ones?
    rel = [(sims[(it[0], it[1])], it[2]) for it in items]
    cut = []
    for t in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        kept = [y for s_, y in rel if s_ >= t]
        dropped = [y for s_, y in rel if s_ < t]
        cut.append({"cutoff": t, "kept": len(kept), "kept_on_topic": round(sum(kept) / max(1, len(kept)), 3),
                    "hidden": len(dropped), "hidden_that_were_on_topic": sum(dropped)})
    res["relevance_cutoffs"] = cut
    if show:
        print(json.dumps(res, indent=1))
    return res
