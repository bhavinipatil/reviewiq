"""HTML cards for the Streamlit UI. Pure functions (data in, HTML string out) so they can be unit-tested.

Every quote card says why it is shown: quotes are ordered by relevance to the question, then by
helpful votes, verified purchase and recency (see aggregate.rerank_evidence and summarize_aspect).
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from .aspects import ASPECT_LABEL

GREEN, RED, AMBER, GREY = "#2fbf71", "#ef5350", "#f5a524", "#8b8d98"
VERDICT = {"positive": ("Mostly positive", GREEN), "negative": ("Mostly negative", RED),
           "mixed": ("Mixed", AMBER), "neutral": ("Mostly just mentioned", GREY), "not_covered": ("Not covered", GREY)}
BASIS = ("How quotes are chosen: most relevant to your question, then most helpful. "
         "Each is checked word-for-word against its review.")

CSS = f"""
<style>
.rq-card {{background:#17181c;border:1px solid #2a2c33;border-radius:14px;padding:18px 20px;margin:12px 0;}}
.rq-head {{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;}}
.rq-topic {{font-size:1.15rem;font-weight:650;color:#f2f3f5;}}
.rq-pill {{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.85rem;font-weight:600;color:#0d0d0f;}}
.rq-sub {{color:#a3a6b1;font-size:.9rem;margin-top:6px;}}
.rq-bar {{display:flex;height:12px;border-radius:999px;overflow:hidden;background:#2a2c33;margin:12px 0 6px;}}
.rq-legend {{display:flex;gap:16px;font-size:.85rem;color:#c9cbd3;flex-wrap:wrap;}}
.rq-dot {{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;}}
.rq-quote {{border-left:3px solid {GREY};background:#1e2026;border-radius:8px;padding:10px 14px;margin:10px 0;}}
.rq-quote p {{margin:0;color:#e9eaee;font-size:.98rem;line-height:1.45;}}
.rq-meta {{color:#9a9da8;font-size:.8rem;margin-top:6px;}}
.rq-star {{color:{AMBER};letter-spacing:1px;}}
.rq-tag {{display:inline-block;background:#2a2c33;color:#c9cbd3;border-radius:6px;padding:1px 7px;font-size:.75rem;margin-left:6px;}}
.rq-basis {{color:#7d808b;font-size:.78rem;margin-top:10px;}}
.rq-chip {{display:inline-block;border:1px solid #3a3d46;border-radius:999px;padding:2px 10px;font-size:.8rem;color:#c9cbd3;margin-top:8px;}}
.rq-grid {{display:grid;grid-template-columns:1fr 1fr;gap:14px;}}
.rq-prod {{background:#1e2026;border-radius:12px;padding:14px 16px;}}
.rq-prod b {{color:#f2f3f5;}}
.rq-warn {{background:#3a2a10;border:1px solid {AMBER};color:#ffd58a;border-radius:10px;padding:10px 14px;margin:10px 0;}}
.rq-score {{font-size:1.05rem;color:#e9eaee;margin:6px 0 2px;}}
.rq-mini {{display:grid;grid-template-columns:180px 1fr 110px;gap:10px;align-items:center;font-size:.88rem;color:#c9cbd3;margin:4px 0;}}
.rq-foot {{color:#7d808b;font-size:.8rem;margin-top:4px;}}
.rq-full {{margin-top:6px;}}
.rq-full summary {{cursor:pointer;color:#8fb4ff;font-size:.8rem;}}
.rq-full div {{color:#c9cbd3;font-size:.9rem;line-height:1.45;margin-top:6px;max-height:260px;overflow-y:auto;}}
.rq-full mark {{background:#3a3d46;color:#f2f3f5;border-radius:3px;padding:0 2px;}}
.rq-cols {{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;}}
.rq-pick {{border-color:{GREEN};}}
.rq-answer p {{margin:6px 0;color:#e9eaee;font-size:1rem;line-height:1.5;}}
@media (max-width: 700px) {{ .rq-grid {{grid-template-columns:1fr;}} .rq-mini {{grid-template-columns:110px 1fr 90px;}} }}
</style>
"""

FEW_OPINIONS = 10          # below this many opinions, a percentage is shown as "too few to judge"


def share_text(pos: int, neg: int) -> str:
    n = pos + neg
    if n == 0:
        return '<span style="color:#8b8d98">no opinions</span>'
    pct = round(100 * pos / n)
    if n < FEW_OPINIONS:
        return (f'<span style="color:#8b8d98"><b>{pct}%</b> positive · only {n} opinion{"s" if n != 1 else ""}, '
                f'too few to judge</span>')
    return f'<b style="color:#f2f3f5;font-size:1.05rem">{pct}%</b> positive · from {n} opinions'

MetaFn = Callable[[str], Optional[dict]]        # review_id -> {"rating", "ts", "verified", "helpful"}


def _e(s) -> str:
    # "$" too: Streamlit renders $...$ as maths, so "costs $20 vs $30" would be garbled
    return html.escape(str(s)).replace("$", "&#36;")


def label(aspect: str) -> str:
    return ASPECT_LABEL.get(aspect, aspect.replace("_", " ").capitalize())


def pill(verdict: str) -> str:
    text, color = VERDICT.get(verdict, (verdict, GREY))
    return f'<span class="rq-pill" style="background:{color}">{_e(text)}</span>'


def bar(pos: int, neu: int, neg: int) -> str:
    total = max(1, pos + neu + neg)
    seg = lambda n, c: f'<div style="width:{100 * n / total:.2f}%;background:{c}"></div>' if n else ""
    return (f'<div class="rq-bar">{seg(pos, GREEN)}{seg(neu, GREY)}{seg(neg, RED)}</div>'
            f'<div class="rq-legend"><span><span class="rq-dot" style="background:{GREEN}"></span>{pos} praise</span>'
            f'<span><span class="rq-dot" style="background:{GREY}"></span>{neu} just mention it</span>'
            f'<span><span class="rq-dot" style="background:{RED}"></span>{neg} complaints</span></div>')


def quote_card(q: dict, meta_fn: MetaFn, side_label: str = "") -> str:
    color = GREEN if q.get("stance", 0) > 0 else RED if q.get("stance", 0) < 0 else GREY
    m = meta_fn(q["review_id"]) or {}
    bits = []
    if m.get("rating"):
        r = int(round(m["rating"]))
        bits.append(f'<span class="rq-star">{"★" * r}{"☆" * (5 - r)}</span>')
    if m.get("ts"):
        bits.append(datetime.fromtimestamp(m["ts"], tz=timezone.utc).strftime("%b %Y"))
    if m.get("verified"):
        bits.append("verified purchase")
    if m.get("helpful"):
        bits.append(f'{m["helpful"]} found this helpful')
    if (q.get("repeats") or 1) > 1:
        bits.append(f'{q["repeats"]} reviewers wrote this')
    side = f'<span class="rq-tag">{_e(side_label)}</span>' if side_label else ""
    return (f'<div class="rq-quote" style="border-left-color:{color}"><p>“{_e(" ".join(str(q["quote"]).split()))}”</p>'
            f'<div class="rq-meta">{" · ".join(bits)}{side}</div>{full_review(q["quote"], m)}</div>')


def full_review(quote: str, m: dict) -> str:
    """'Read full review' under a quote: the whole review (title + text), with the quoted sentence highlighted.
    Shown only when the review says more than the quote."""
    text = re.sub(r"<br\s*/?>", "\n", (m.get("text") or ""), flags=re.I).strip()   # Amazon text has <br /> tags
    title = (m.get("title") or "").strip()
    if not text or " ".join(text.split()) == " ".join((quote or "").split()):
        return ""
    body = _e(text)
    q = _e(quote or "")
    if q and q in body:
        body = body.replace(q, f"<mark>{q}</mark>", 1)
    body = re.sub(r"\s*\n\s*", "<br>", body)        # no raw line breaks: a blank line would end Streamlit's HTML block
    head = f"<b>{_e(title)}</b><br>" if title else ""
    return f'<details class="rq-full"><summary>Read full review</summary><div>{head}{body}</div></details>'


def topic_card(a: dict, meta_fn: MetaFn, reviews_total: Optional[int] = None, prefer: Optional[str] = None) -> str:
    """One topic: verdict, praise/complaint bar, weighted share, trend, and the best quotes from both sides."""
    head = f'<div class="rq-head"><span class="rq-topic">{_e(label(a["aspect"]))}</span>{pill(a["verdict"])}</div>'
    if a["verdict"] == "not_covered":
        total = a.get("reviews_total") or reviews_total
        n = a["mentions"]
        how_many = "none" if n == 0 else f"only {n}"
        return (f'<div class="rq-card">{head}<div class="rq-sub">The reviews don\'t really cover this: {how_many} of the '
                f'{total} reviews we indexed for this product mention it, so we don\'t guess.</div></div>')
    sub = mention_line(a)
    if 0 < a["positive"] + a["negative"] < FEW_OPINIONS:
        sub += f' <b>Only {a["positive"] + a["negative"]} give an opinion, so treat this as a weak signal.</b>'
    if a.get("w_share_pos") is not None:
        sub += (f' Weighted by helpful votes, recency and verified purchase: '
                f'<b>{round(100 * a["w_share_pos"])}% positive</b>.')
    trend = f'<div class="rq-chip">Trend: {_e(a["trend"])}</div>' if a.get("trend") else ""
    pos, neg = a.get("evidence_pos") or [], a.get("evidence_neg") or []
    lead_neg = prefer == "neg" or (prefer is None and a["verdict"] == "negative")
    primary, other = (neg, pos) if lead_neg else (pos, neg)
    quotes = "".join(quote_card(q, meta_fn) for q in primary[:2])
    if other:
        quotes += quote_card(other[0], meta_fn, "other side")
    return (f'<div class="rq-card">{head}{bar(a["positive"], a.get("neutral", 0), a["negative"])}'
            f'<div class="rq-sub">{sub}</div>{trend}{quotes}</div>')


def all_topics(aspects: List[dict]) -> str:
    rows = "".join(
        f'<div class="rq-mini"><span>{_e(label(a["aspect"]))}</span>'
        f'{bar_compact(a["positive"], a.get("neutral", 0), a["negative"])}'
        f'<span>{a["mentions"]} mentions</span></div>' for a in sorted(aspects, key=lambda a: -a["mentions"]))
    return (f'<div class="rq-card"><div class="rq-topic">Every topic reviewers talk about</div>'
            f'<div class="rq-foot">Green = praise, grey = just mention it, red = complaints.</div>{rows}</div>')


def overview_groups(aspects: List[dict], mode: str, top_n: int = 3) -> List[tuple]:
    """Which topics an overview question shows as full cards: [(heading, [topic dicts])].
    'pros and cons' -> strengths then weaknesses (no topic twice); 'complaints' / 'praise' -> the top topics."""
    if mode == "both":
        pros = sorted([a for a in aspects if a["positive"] > a["negative"]], key=lambda a: -a["positive"])[:2]
        used = {a["aspect"] for a in pros}
        cons = sorted([a for a in aspects if a["negative"] > 0 and a["aspect"] not in used],
                      key=lambda a: -a["negative"])[:2]
        return [("👍 Strengths", pros), ("👎 Weaknesses", cons)]
    count = (lambda a: a["negative"]) if mode == "neg" else (lambda a: a["positive"])
    title = {"neg": "Most common complaints", "pos": "Most common praise"}.get(mode, "Topics")
    return [(title, [a for a in sorted(aspects, key=lambda a: -count(a))[:top_n] if count(a) > 0])]


def pros_cons(aspects: List[dict], meta_fn: MetaFn, top_n: int = 2) -> str:
    """'Pros and cons?': strongest praised topics, then the most complained-about ones (no topic twice)."""
    pros = sorted([a for a in aspects if a["positive"] > a["negative"]], key=lambda a: -a["positive"])[:top_n]
    used = {a["aspect"] for a in pros}
    cons = sorted([a for a in aspects if a["negative"] > 0 and a["aspect"] not in used],
                  key=lambda a: -a["negative"])[:top_n]
    out = ['<div class="rq-score">👍 Strengths</div>']
    out += [summary_card(a) for a in pros] or ['<div class="rq-sub">No clearly praised topic.</div>']
    out.append('<div class="rq-score">👎 Weaknesses</div>')
    out += [summary_card(a) for a in cons] or ['<div class="rq-sub">No common complaints.</div>']
    out.append(all_topics(aspects))
    return "".join(out)


def summary_sentence(a: dict) -> str:
    """One plain sentence built only from the counts (no model, nothing invented)."""
    lab = label(a["aspect"]).lower()
    pos, neg, m = a["positive"], a["negative"], a["mentions"]
    op = pos + neg
    if a["verdict"] == "not_covered":
        return f"Reviewers rarely mention {lab}."
    if op == 0:
        return f"{m} reviewers mention {lab}, but without a clear opinion."
    if a["verdict"] == "positive":
        s = f"Most reviewers are happy with the {lab}: {pos} of {op} opinions are positive."
    elif a["verdict"] == "negative":
        s = f"Most reviewers are unhappy with the {lab}: {neg} of {op} opinions are complaints."
    elif a["verdict"] == "mixed":
        s = f"Opinions on the {lab} are split: {pos} positive and {neg} complaints."
    else:
        s = f"{m} reviewers mention the {lab}, mostly without a clear opinion."
    if a.get("trend"):
        s += f" Lately there are {a['trend']}."
    return s


def mention_line(a: dict) -> str:
    """'117 of this product's 400 reviews talk about installation: 70 praise, 27 complaints, 20 just mention it.'"""
    lab = label(a["aspect"]).lower()
    return (f'{a["mentions"]} of this product\'s {a.get("reviews_total", "?")} reviews talk about {_e(lab)}: '
            f'{a["positive"]} praise, {a["negative"]} complaint{"" if a["negative"] == 1 else "s"}, '
            f'{a.get("neutral", 0)} just mention it.')


def summary_card(a: dict) -> str:
    """Top-of-page summary for one topic: verdict, bar, one plain sentence. Reviews are shown separately."""
    head = f'<div class="rq-head"><span class="rq-topic">{_e(label(a["aspect"]))}</span>{pill(a["verdict"])}</div>'
    if a["verdict"] == "not_covered":
        return topic_card(a, lambda _id: None)
    op = a["positive"] + a["negative"]
    detail = mention_line(a)
    if a.get("w_share_pos") is not None and op:
        detail += (f' Weighted by helpful votes, recency and verified purchase: '
                   f'<b>{round(100 * a["w_share_pos"])}% positive</b>.')
    if 0 < op < FEW_OPINIONS:
        detail += f' <b>Only {op} give an opinion, so treat this as a weak signal.</b>'
    return (f'<div class="rq-card">{head}<div class="rq-score" style="margin:10px 0 4px">{_e(summary_sentence(a))}</div>'
            f'{bar(a["positive"], a.get("neutral", 0), a["negative"])}<div class="rq-sub">{detail}</div></div>')


def overview_cards(aspects: List[dict], mode: str, meta_fn: MetaFn, top_n: int = 3) -> str:
    """'What do people complain about?': the top topics as full cards, then every topic at a glance."""
    count = (lambda a: a["negative"]) if mode == "neg" else (lambda a: a["positive"])
    title = {"neg": "Most common complaints", "pos": "Most common praise",
             "both": "Praise and complaints at a glance"}.get(mode, "Topics")
    if mode == "both":
        return pros_cons(aspects, meta_fn)
    ranked = sorted(aspects, key=lambda a: -count(a))
    out = [f'<div class="rq-score">{_e(title)}</div>']
    out += [summary_card(a) for a in ranked[:top_n] if count(a) > 0]
    out.append(all_topics(aspects))
    return "".join(out)


def bar_compact(pos: int, neu: int, neg: int) -> str:
    total = max(1, pos + neu + neg)
    seg = lambda n, c: f'<div style="width:{100 * n / total:.2f}%;background:{c}"></div>' if n else ""
    return f'<div class="rq-bar" style="margin:0">{seg(pos, GREEN)}{seg(neu, GREY)}{seg(neg, RED)}</div>'


def freeform_card(intro: str, citations: List[dict], meta_fn: MetaFn) -> str:
    if not citations:
        return f'<div class="rq-card"><div class="rq-sub">{_e(intro)}</div></div>'
    quotes = "".join(quote_card(c, meta_fn) for c in citations)
    return f'<div class="rq-card"><div class="rq-sub">{_e(intro)}</div>{quotes}</div>'


def compare_parts(res: dict, names: Dict[str, str], types: Dict[str, str], meta_fn: MetaFn,
                  warning: Optional[str] = None, review_counts: Optional[Dict[str, int]] = None):
    """Two products side by side: (scoreboard html, [(topic, topic card html)]). Cards hold the numbers only;
    the app shows every review of a topic right under its card."""
    asins = res["asin"].split(",")
    a, b = asins[0], asins[1]
    head = "".join(
        f'<div class="rq-prod"><span class="rq-tag" style="margin:0 6px 0 0">#{i + 1}</span><b>{_e(names.get(x, x))}</b>'
        f'<div class="rq-meta">{_e(types.get(x, ""))}'
        f'{" · " + format(review_counts[x], ",") + " reviews" if review_counts and x in review_counts else ""}</div></div>'
        for i, x in enumerate((a, b)))
    out = [f'<div class="rq-grid">{head}</div>']
    if warning:
        out.append(f'<div class="rq-warn">⚠ {_e(warning)}</div>')
    rows = res.get("aspects") or []
    wins = {a: sum(r.get("result") == a for r in rows), b: sum(r.get("result") == b for r in rows)}
    close = sum(r.get("result") == "too_close" for r in rows)
    if review_counts and min(review_counts.get(a, 0), review_counts.get(b, 0)) < 50:
        small = a if review_counts.get(a, 0) < review_counts.get(b, 0) else b
        out.append(f'<div class="rq-warn">ⓘ #{1 if small == a else 2} has only {review_counts.get(small, 0)} reviews, '
                   f'so many topics have too few opinions to compare fairly.</div>')
    out.append(f'<div class="rq-score">#1 better on <b>{wins[a]}</b> · #2 better on <b>{wins[b]}</b> · '
               f'too close to call on <b>{close}</b> of {len(rows)} topics</div>'
               f'<div class="rq-foot">"Better" only when the gap is unlikely to be chance (two-proportion z-test, '
               f'95% level). Percentages are the share of praise among reviews that give an opinion.</div>')
    cards = []
    for r in rows:
        res_txt = r.get("result")
        badge = ('<span class="rq-pill" style="background:%s">%s</span>' %
                 ((GREEN, "#1 better") if res_txt == a else (GREEN, "#2 better") if res_txt == b
                  else (GREY, "Too close to call") if res_txt == "too_close" else (GREY, "Not enough reviews")))
        cols = []
        for i, x in enumerate((a, b)):
            p = r["products"][x]
            opinions = p["positive"] + p["negative"]
            cols.append(f'<div><div class="rq-sub" style="margin-top:0"><span class="rq-tag" style="margin:0 6px 0 0">'
                        f'#{i + 1}</span><b style="color:#f2f3f5">{_e(names.get(x, x))}</b></div>'
                        f'<div class="rq-sub">{share_text(p["positive"], p["negative"])}</div>'
                        f'{bar(p["positive"], max(0, p["mentions"] - opinions), p["negative"])}</div>')
        cards.append((r["topic"], f'<div class="rq-card"><div class="rq-head"><span class="rq-topic">'
                                  f'{_e(label(r["topic"]))}</span>{badge}</div>'
                                  f'<div class="rq-grid" style="margin-top:8px">{cols[0]}{cols[1]}</div></div>'))
    return "".join(out), cards


def compare_view(res: dict, names: Dict[str, str], types: Dict[str, str], meta_fn: MetaFn,
                 warning: Optional[str] = None, review_counts: Optional[Dict[str, int]] = None) -> str:
    head, cards = compare_parts(res, names, types, meta_fn, warning, review_counts)
    return head + "".join(c for _, c in cards)

def _clean_answer(text: str) -> List[str]:
    """The checked answer without its [F#] source tags (they are listed under 'How this answer was made')."""
    lines = [re.sub(r"\s*\[F\d+(?:\s*,\s*F\d+)*\](\s*\[F\d+(?:\s*,\s*F\d+)*\])*", "", ln).strip()
             for ln in (text or "").splitlines()]
    return [ln for ln in lines if ln]


_DETAIL_LINE = re.compile(r"^(Options:|#\d+ on .+\((praise|complaint)\):|.+\(your main need\):|[^:]+: #\d+ (\d+% positive|too few opinions))")


def short_answer(dec: dict) -> List[str]:
    """The checked answer for the top card. The template's per-topic numbers and quotes are drawn as cards
    below, so only its verdict sentences are kept; an LLM-written answer is shown whole."""
    lines = _clean_answer(dec.get("text", ""))
    if dec.get("writer") != "template":
        return lines
    kept = [ln for ln in lines if not _DETAIL_LINE.match(ln)]
    return kept or lines


def decide_parts(dec: dict, types: Dict[str, str], meta_fn: MetaFn,
                 review_counts: Optional[Dict[str, int]] = None,
                 display_names: Optional[Dict[str, str]] = None):
    """'Help me decide': (pick + checked answer + options html, [(topic, card html)]). Each need's card shows every
    option's praise share and bar (numbers only); the app shows every review of that topic right under it."""
    labels, ranking = dec["labels"], dec["ranking"]
    # the app's names add the product id when two products share a short name, so the options can be told apart
    names = {a: (display_names or {}).get(a) or dec["names"].get(a, a) for a in labels}
    pick = dec["pick"]
    pick_fact = next((f for f in dec.get("facts") or [] if f.get("kind") == "pick"), {})
    clear = (pick_fact.get("data") or {}).get("confidence") == "clear"
    sure = (f'<span class="rq-pill" style="background:{GREEN}">Clear winner</span>' if clear else
            f'<span class="rq-pill" style="background:{AMBER}">Close call</span>')
    answer = "".join(f"<p>{_e(ln)}</p>" for ln in short_answer(dec))
    out = [f'<div class="rq-card rq-pick"><div class="rq-head"><span class="rq-topic">Our pick: '
           f'{_e(labels[pick])} {_e(names[pick])}</span>{sure}</div><div class="rq-answer">{answer}</div></div>']

    prods = []
    for r in ranking:
        a = r["asin"]
        n = (review_counts or {}).get(a)
        info = " · ".join(x for x in (_e(types.get(a, "")), f"{n:,} reviews" if n else "") if x)
        star = f'<span class="rq-tag" style="background:{GREEN};color:#0d0d0f">our pick</span>' if a == pick else ""
        prods.append(f'<div class="rq-prod"><span class="rq-tag" style="margin:0 6px 0 0">{_e(labels[a])}</span>'
                     f'<b>{_e(names[a])}</b>{star}<div class="rq-meta">{info}</div>'
                     f'<div class="rq-sub">Match score <b style="color:#f2f3f5">{round(100 * r["score"])}</b> / 100</div></div>')
    out.append(f'<div class="rq-cols">{"".join(prods)}</div>')

    cards = []
    for nd in dec.get("needs") or []:
        t = nd["topic"]
        main = '<span class="rq-chip" style="margin:0">matters most</span>' if nd.get("weight", 1) > 1 else ""
        cols = []
        for r in ranking:
            a = r["asin"]
            v = r["topics"].get(t) or {"positive": 0, "negative": 0, "mentions": 0}
            opinions = v["positive"] + v["negative"]
            none = '' if v["mentions"] else '<div class="rq-foot">No reviews talk about this.</div>'
            cols.append(f'<div><div class="rq-sub" style="margin-top:0"><span class="rq-tag" style="margin:0 6px 0 0">'
                        f'{_e(labels[a])}</span><b style="color:#f2f3f5">{_e(names[a])}</b></div>'
                        f'<div class="rq-sub">{share_text(v["positive"], v["negative"])}</div>'
                        f'{bar(v["positive"], max(0, v["mentions"] - opinions), v["negative"])}{none}</div>')
        cards.append((t, f'<div class="rq-card"><div class="rq-head"><span class="rq-topic">{_e(label(t))}</span>{main}'
                         f'</div><div class="rq-cols" style="margin-top:10px">{"".join(cols)}</div></div>'))
    return "".join(out), cards


def decide_view(dec: dict, types: Dict[str, str], meta_fn: MetaFn,
                review_counts: Optional[Dict[str, int]] = None,
                display_names: Optional[Dict[str, str]] = None) -> str:
    top, cards = decide_parts(dec, types, meta_fn, review_counts, display_names)
    return top + "".join(c for _, c in cards)
