"""Compare taggers on a human-checked GOLD set of sentences.

Gold file (jsonl), one sentence per line:
    {"id": "...", "sentence": "...", "slice": "random"|"enriched", "labels": {"battery": "negative"}}
`labels` lists only the topics the sentence is about; {} means "no topic". Opinion words: positive,
negative, neutral.

Metrics (counted over every (sentence, topic) pair):
  detect F1   did the tagger find the right topics, ignoring the opinion
  joint F1    topic AND opinion both right  <- the number that matters
  stance acc  among topics both found, how often the opinion matched
Joint-F1 gets a bootstrap 95% interval over sentences, because a few hundred sentences is a small sample
and a 2-point difference is often noise. "random" sentences are an unbiased sample; "enriched" ones were
picked because a topic word appears, so they say more about opinion accuracy than about missed topics.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tagger import ASPECT_IDS, NAME_STANCE, STANCE_NAME, Tagger

Pairs = Dict[str, int]


def normalize_labels(labels) -> Pairs:
    out: Pairs = {}
    for a, v in (labels or {}).items():
        if a not in ASPECT_IDS:
            raise ValueError(f"unknown topic '{a}' in gold labels (valid: {', '.join(ASPECT_IDS)})")
        if isinstance(v, str):
            if v.lower() not in NAME_STANCE:
                raise ValueError(f"unknown opinion '{v}' for topic '{a}' (use positive, negative, neutral)")
            v = NAME_STANCE[v.lower()]
        if v not in (-1, 0, 1):
            raise ValueError(f"bad stance {v!r} for topic '{a}'")
        out[a] = int(v)
    return out


def load_gold(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("labels") is None:
                continue                                 # not labelled yet
            r["labels"] = normalize_labels(r["labels"])
            rows.append(r)
    if not rows:
        raise ValueError(f"{path}: no labelled rows")
    return rows


def prf(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def per_sentence_counts(gold: Pairs, pred: Pairs) -> Dict[str, int]:
    gs, ps = set(gold), set(pred)
    both = gs & ps
    return {"d_tp": len(both), "d_fp": len(ps - gs), "d_fn": len(gs - ps),
            "j_tp": sum(gold[a] == pred[a] for a in both),
            "j_fp": len(ps) - sum(gold[a] == pred[a] for a in both),
            "j_fn": len(gs) - sum(gold[a] == pred[a] for a in both),
            "stance_ok": sum(gold[a] == pred[a] for a in both), "both": len(both)}


KEYS = ["d_tp", "d_fp", "d_fn", "j_tp", "j_fp", "j_fn", "stance_ok", "both"]


def summarize(counts: np.ndarray) -> Dict[str, float]:
    t = dict(zip(KEYS, counts.sum(axis=0)))
    _, _, d_f1 = prf(t["d_tp"], t["d_fp"], t["d_fn"])
    jp, jr, j_f1 = prf(t["j_tp"], t["j_fp"], t["j_fn"])
    return {"detect_f1": d_f1, "joint_p": jp, "joint_r": jr, "joint_f1": j_f1,
            "stance_acc": t["stance_ok"] / t["both"] if t["both"] else 0.0}


def evaluate_tagger(tagger: Tagger, gold: Sequence[dict], bootstrap: int = 1000, seed: int = 7) -> Dict:
    sents = [g["sentence"] for g in gold]
    t0 = time.perf_counter()
    tags = tagger.tag_sentences(sents)
    secs = time.perf_counter() - t0
    preds = [{a: st for a, (st, _) in t.items()} for t in tags]
    counts = np.array([[per_sentence_counts(g["labels"], p)[k] for k in KEYS] for g, p in zip(gold, preds)],
                      dtype=float)
    res = {"name": tagger.name, "n": len(gold), "sent_per_s": len(gold) / secs if secs > 0 else float("inf"),
           **summarize(counts)}
    rng = np.random.default_rng(seed)
    boots = [summarize(counts[rng.integers(0, len(gold), len(gold))])["joint_f1"] for _ in range(bootstrap)] \
        if bootstrap else []
    res["joint_ci"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else None
    res["slices"] = {}
    for s in sorted({g.get("slice", "all") for g in gold}):
        m = np.array([g.get("slice", "all") == s for g in gold])
        res["slices"][s] = {"n": int(m.sum()), **summarize(counts[m])}
    per_aspect: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    for g, p in zip(gold, preds):
        for a in set(g["labels"]) | set(p):
            ok = a in g["labels"] and a in p and g["labels"][a] == p[a]
            per_aspect[a][0] += ok
            per_aspect[a][1] += (a in p) and not ok
            per_aspect[a][2] += (a in g["labels"]) and not ok
    res["per_aspect"] = {a: {"support": sum(1 for g in gold if a in g["labels"]), "f1": prf(*v)[2]}
                         for a, v in per_aspect.items()}
    errors = []
    for g, p in zip(gold, preds):
        if g["labels"] != p:
            errors.append({"sentence": g["sentence"], "gold": {a: STANCE_NAME[s] for a, s in g["labels"].items()},
                           "pred": {a: STANCE_NAME[s] for a, s in p.items()}})
    res["errors"] = errors
    return res


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_markdown(results: Sequence[Dict], gold: Sequence[dict], max_errors: int = 8) -> str:
    n_pairs = sum(len(g["labels"]) for g in gold)
    L = ["# Tagger comparison on the gold set", "",
         f"Gold set: {len(gold)} sentences, {n_pairs} labelled (sentence, topic) pairs. "
         f"Joint F1 has a bootstrap 95% interval; treat gaps smaller than the interval as noise.", "",
         "| Tagger | Detect F1 | Joint F1 (95% CI) | Stance acc | Sentences/s |", "|---|---|---|---|---|"]
    for r in results:
        ci = f" ({pct(r['joint_ci'][0])} to {pct(r['joint_ci'][1])})" if r["joint_ci"] else ""
        L.append(f"| {r['name']} | {pct(r['detect_f1'])} | {pct(r['joint_f1'])}{ci} | "
                 f"{pct(r['stance_acc'])} | {r['sent_per_s']:.1f} |")
    L += ["", "## By slice (joint F1)", "", "| Tagger | " + " | ".join(sorted(results[0]["slices"])) + " |",
          "|---|" + "---|" * len(results[0]["slices"])]
    for r in results:
        L.append(f"| {r['name']} | " + " | ".join(f"{pct(r['slices'][s]['joint_f1'])} (n={r['slices'][s]['n']})"
                                                  for s in sorted(r["slices"])) + " |")
    L += ["", "`random` sentences are an unbiased sample. `enriched` sentences were picked because a topic word "
              "appears, which favours word-list methods on missed-topic errors.", "",
          "## Per-topic joint F1 (topics with at least 5 gold labels)", ""]
    topics = sorted({a for r in results for a, v in r["per_aspect"].items() if v["support"] >= 5})
    if topics:
        L += ["| Topic | Support | " + " | ".join(r["name"] for r in results) + " |", "|---|---|" + "---|" * len(results)]
        for a in topics:
            sup = results[0]["per_aspect"].get(a, {}).get("support", 0)
            L.append(f"| {a} | {sup} | " + " | ".join(pct(r["per_aspect"].get(a, {"f1": 0})["f1"]) for r in results) + " |")
    L += ["", "## Error analysis (first few mistakes per tagger)"]
    for r in results:
        L += ["", f"### {r['name']}  ({len(r['errors'])} wrong sentences of {r['n']})", ""]
        for e in r["errors"][:max_errors]:
            L.append(f"- \"{e['sentence'][:160]}\"  gold={e['gold']}  predicted={e['pred']}")
    return "\n".join(L) + "\n"


def compare(taggers: Sequence[Tagger], gold_path: str, out_path: Optional[str] = None, bootstrap: int = 1000) -> str:
    gold = load_gold(gold_path)
    results = [evaluate_tagger(t, gold, bootstrap) for t in taggers]
    md = render_markdown(results, gold)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(md)
    return md


def tune_threshold(model_dir: str, dev_path: str, device: str = "auto", save: bool = True,
                   grid: Optional[Sequence[float]] = None) -> Dict:
    """Find the confidence cut-off that gives the best joint F1 on a DEV set (never the gold set).
    A topic the model proposes with confidence below the cut-off is dropped, which removes extra topics.
    One number is tuned, so a small dev set (100 sentences) is enough. Saved as `min_conf` in tagger_meta.json."""
    from .tagger import HFTagger
    dev = load_gold(dev_path)
    tagger = HFTagger(model_dir, device=device, min_conf=0.0)
    tags = tagger.tag_sentences([d["sentence"] for d in dev])
    grid = list(grid) if grid is not None else [round(x, 2) for x in np.arange(0.0, 0.96, 0.05)]
    rows = []
    for t in grid:
        preds = [{a: st for a, (st, c) in tg.items() if c >= t} for tg in tags]
        counts = np.array([[per_sentence_counts(d["labels"], p)[k] for k in KEYS] for d, p in zip(dev, preds)],
                          dtype=float)
        s = summarize(counts)
        rows.append({"min_conf": t, "joint_f1": s["joint_f1"], "detect_f1": s["detect_f1"]})
    best = max(rows, key=lambda r: (round(r["joint_f1"], 4), -abs(r["min_conf"] - 0.5)))
    if save:
        path = f"{model_dir.rstrip('/')}/tagger_meta.json"
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        meta["min_conf"] = best["min_conf"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    return {"best": best, "curve": rows, "n_dev": len(dev), "saved": save}
