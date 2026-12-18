"""Compare two (or more) products topic by topic, with a significance check.

"Product A is better on price" is only said when the gap in praise share is unlikely to be chance
(two-proportion z-test on the praise/complaint counts, |z| >= 1.96). Otherwise the answer says
"too close to call". Weighted shares (helpful votes, recency, verified) are shown, but the test uses
raw counts because a z-test needs counts of independent reviews.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .aggregate import AspectSummary, rerank_evidence, summarize_aspect
from .aspects import ASPECT_LABEL, ASPECTS
from .config import Config


def two_prop_z(p1: int, n1: int, p2: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 0.0
    pooled = (p1 + p2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return (p1 / n1 - p2 / n2) / se if se > 0 else 0.0


def pick_topics(corpus, asins: List[str], topics: List[str], cfg: Config, max_topics: int = 5) -> List[str]:
    if topics:
        return topics
    scored = []
    for a in ASPECTS:
        s = [summarize_aspect(corpus, x, a, cfg) for x in asins]
        if all(v.verdict != "not_covered" for v in s):
            scored.append((sum(v.mentions for v in s), a))
    return [a for _, a in sorted(scored, reverse=True)[:max_topics]]


def compare(corpus, asins: List[str], topics: List[str], cfg: Optional[Config] = None,
            z_crit: float = 1.96) -> Tuple[str, List[dict], List[dict]]:
    """Returns (draft text, citations, per-topic rows)."""
    cfg = cfg or corpus.cfg
    names = {a: f"#{i + 1}" for i, a in enumerate(asins)}
    topics = pick_topics(corpus, asins, topics, cfg)
    lines = ["Products: " + "; ".join(f"{names[a]} = {corpus.products[a].title[:70]}" for a in asins)]
    cites: List[dict] = []
    rows: List[dict] = []
    if not topics:
        lines.append("The reviews don't cover any topic well enough for both products to compare them.")
        return "\n".join(lines), cites, rows
    for t in topics:
        label = ASPECT_LABEL.get(t, t)
        sums: Dict[str, AspectSummary] = {a: summarize_aspect(corpus, a, t, cfg) for a in asins}
        if getattr(cfg, "quote_rerank", False):
            sums = {a: rerank_evidence(v, label, corpus.embedder) for a, v in sums.items()}
        missing = [a for a in asins if sums[a].verdict == "not_covered" or sums[a].positive + sums[a].negative == 0]
        parts = []
        for a in asins:
            s = sums[a]
            if a in missing:
                parts.append(f"{names[a]}: not enough reviews ({s.mentions} mention it)")
            else:
                raw = s.positive / (s.positive + s.negative)         # the z-test below uses these raw counts
                w = f"; weighted {round(100 * s.w_share_pos)}%" if s.w_share_pos is not None else ""
                parts.append(f"{names[a]}: {round(100 * raw)}% positive ({s.positive} praise / {s.negative} complain{w})")
        row = {"topic": t, "products": {a: {"positive": sums[a].positive, "negative": sums[a].negative,
                                            "mentions": sums[a].mentions, "w_share_pos": sums[a].w_share_pos,
                                            "verdict": sums[a].verdict} for a in asins}}
        if missing or len(asins) != 2:
            row["result"] = "not_comparable" if missing else "see_counts"
            verdict = " Not enough evidence to compare." if missing else ""
        else:
            a, b = asins
            sa, sb = sums[a], sums[b]
            z = two_prop_z(sa.positive, sa.positive + sa.negative, sb.positive, sb.positive + sb.negative)
            row["z"] = round(z, 2)
            if abs(z) >= z_crit:
                win = a if z > 0 else b
                row["result"] = win
                verdict = f" {names[win]} is clearly better (gap unlikely to be chance, z={abs(z):.1f})."
            else:
                row["result"] = "too_close"
                verdict = f" Too close to call (z={abs(z):.1f})."
        line = f"{label}: " + " vs ".join(parts) + "." + verdict
        quotes = []
        as_dict = lambda e: {"review_id": e.review_id, "quote": e.quote, "stance": e.stance}
        for a in asins:
            if a in missing:
                continue
            s = sums[a]
            # both sides for every product: the best praise and the best complaint (most relevant first),
            # plus up to 10 more of each for the "read more" view
            row.setdefault("evidence", {})[a] = {"pos": [as_dict(e) for e in s.evidence_pos[:10]],
                                                 "neg": [as_dict(e) for e in s.evidence_neg[:10]]}
            shown = [e for e in (s.evidence_pos[:1] + s.evidence_neg[:1])]
            if shown:
                row.setdefault("quotes", {})[a] = as_dict(shown[0])        # kept for API clients
            for e in shown:
                cites.append({"n": len(cites) + 1, "review_id": e.review_id, "quote": e.quote,
                              "stance": e.stance, "asin": a})
                quotes.append(f'{names[a]} ({"praise" if e.stance > 0 else "complaint"}): "{e.quote}" [{len(cites)}]')
        lines.append(line + ("\n   " + "\n   ".join(quotes) if quotes else ""))
        rows.append(row)
    return "\n".join(lines), cites, rows
