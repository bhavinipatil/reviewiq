"""Step 1 and 2 of the training pipeline: pick sentences, then label them.

  sample_sentences  pick sentences from real reviews. Mix of `random` (unbiased) and `enriched`
                    (a topic word appears, so there are more positive examples to learn from).
                    The topic-word check only SELECTS sentences; it never provides a label.
  run_labeling      ask an LLM to label them. Resumable: it appends to the output file and skips ids
                    already done, so a Colab disconnect or Ctrl-C loses nothing.

The same sampler makes the GOLD set (sentences a human/strong model labels as the answer key) and the
TRAINING set; `exclude_review_ids` keeps the two from sharing a review.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from .aspects import detect_aspects, sentence_spans
from .schema import Review
from .tagger import STANCE_NAME, LLMTagger


def norm_sentence(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def review_id_of(sentence_id: str) -> str:
    return sentence_id.rsplit("#", 1)[0]


def sample_sentences(reviews: Sequence[Review], n: int, seed: int = 13, enriched_frac: float = 0.5,
                     exclude_review_ids: Set[str] = frozenset(), exclude_sentences: Set[str] = frozenset(),
                     min_chars: int = 15, max_chars: int = 400, pool_factor: int = 25) -> List[dict]:
    rng = random.Random(seed)
    order = [r for r in reviews if r.id not in exclude_review_ids]
    rng.shuffle(order)
    seen = {norm_sentence(s) for s in exclude_sentences}       # also drops copy-pasted duplicate sentences
    pool: List[dict] = []
    for r in order:
        for k, (s, e) in enumerate(sentence_spans(r.text)):
            sent = r.text[s:e]
            if not (min_chars <= len(sent) <= max_chars):
                continue
            key = norm_sentence(sent)
            if key in seen:
                continue
            seen.add(key)
            pool.append({"id": f"{r.id}#{k}", "asin": r.asin, "sentence": sent})
        if len(pool) >= n * pool_factor:
            break
    rng.shuffle(pool)
    n_enriched = int(round(n * enriched_frac))
    random_part = pool[:n - n_enriched]
    taken = {p["id"] for p in random_part}
    flagged = [p for p in pool[n - n_enriched:] if p["id"] not in taken and detect_aspects(p["sentence"])]
    out = [{**p, "slice": "random"} for p in random_part] + [{**p, "slice": "enriched"} for p in flagged[:n_enriched]]
    rng.shuffle(out)
    return out


def run_labeling(sentences_path: str, out_path: str, tagger: LLMTagger, limit: Optional[int] = None,
                 log: Callable[[str], None] = print, log_every: int = 50) -> Dict[str, int]:
    rows = read_jsonl(sentences_path)
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [r for r in rows if r["id"] not in done]
    if limit:
        todo = todo[:limit]
    log(f"{len(rows)} sentences, {len(done)} already labelled, {len(todo)} to do "
        f"(votes={tagger.votes}, workers={tagger.workers})")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    stats = {"written": 0, "failed": 0}
    t0 = time.perf_counter()
    chunk = max(1, getattr(tagger.backend, "batch_size", 1)) if getattr(tagger.backend, "batched", False) \
        else max(1, tagger.workers * 8)
    seen = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), chunk):
            part = todo[b:b + chunk]
            for r, res in zip(part, tagger.label_batch([r["sentence"] for r in part])):
                if res is None:
                    stats["failed"] += 1                       # not written, so a re-run will retry it
                    continue
                tags, votes, unstable = res
                f.write(json.dumps({
                    "id": r["id"], "sentence": r["sentence"], "slice": r.get("slice", ""),
                    "labels": {a: STANCE_NAME[st] for a, (st, _) in tags.items()},
                    "agreement": min([c for _, c in tags.values()], default=1.0),
                    "votes": votes, "unstable": unstable}, ensure_ascii=False) + "\n")
                stats["written"] += 1
            f.flush()
            seen += len(part)
            if (b // chunk) % max(1, log_every // chunk) == 0 or seen == len(todo):
                rate = seen / (time.perf_counter() - t0)
                log(f"  {seen}/{len(todo)}  {rate:.1f} sentences/s  failed={stats['failed']} "
                    f"parse_errors={tagger.parse_errors}")
    return stats


# ---------------------------------------------------------------- gold set: compact export / merge
def export_compact(todo_path: str) -> List[str]:
    """One line per sentence: number, slice, sentence. Short enough to paste into a chat."""
    rows = read_jsonl(todo_path)
    return [f"{i}\t{r.get('slice', '')}\t{r['sentence'].replace(chr(9), ' ')}" for i, r in enumerate(rows, 1)]


def merge_compact_labels(todo_path: str, labels_text: str, out_path: str) -> Dict[str, int]:
    """labels_text lines look like  `12  battery:negative,sound:positive`  or  `13  -`  (no topic).
    Writes the gold jsonl with `labels` filled in for every numbered line; unlisted sentences stay unlabelled."""
    from .tagger_eval import normalize_labels
    rows = read_jsonl(todo_path)
    done = 0
    for ln, line in enumerate(labels_text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        try:
            idx = int(parts[0])
            raw = parts[1].strip() if len(parts) > 1 else "-"
            labels = {}
            if raw not in ("-", "{}", ""):
                for item in raw.split(","):
                    a, st = item.strip().split(":")
                    labels[a.strip()] = st.strip()
            rows[idx - 1]["labels"] = normalize_labels(labels)
        except (ValueError, IndexError) as e:
            raise ValueError(f"labels line {ln} ('{line[:60]}'): {e}") from None
        done += 1
    write_jsonl(out_path, rows)
    return {"labelled": sum(1 for r in rows if r.get("labels") is not None), "total": len(rows), "lines_read": done}
