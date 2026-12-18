"""Aspect lexicon + a transparent, rule-based stance classifier.

Why rule-based: it is deterministic, free, and fast enough to annotate every review once at
index time. It is deliberately a swappable component: `annotate()` can be replaced by an LLM or
a fine-tuned classifier that returns the same `Dict[aspect, AspectMention]` shape.

Known weaknesses (measure them in eval, do not hide them): sarcasm, rare phrasing
("gave out within a month"), and cue words that are ambiguous across aspects.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Dict, Iterator, List, Tuple

# Topic nouns: words that say WHAT the reviewer is talking about.
ASPECTS: Dict[str, List[str]] = {
    "battery": ["battery", "batteries", "battery life", "charge", "charges", "charging"],
    "fit_size": ["fit", "fits", "fitting", "size", "sizes", "sizing", "sized", "dimensions"],
    "durability": ["durability", "build quality", "construction", "stitching", "zipper", "zippers",
                   "hinge", "well made", "poorly made", "wear and tear"],
    "price_value": ["price", "priced", "cost", "value", "money", "pricing"],
    "sound": ["sound", "audio", "bass", "treble", "volume", "speaker", "speakers", "microphone", "mic"],
    "screen": ["screen", "display", "brightness", "resolution", "glare"],
    "noise": ["noise", "humming", "rattle", "rattling", "decibels"],
    "comfort": ["comfort", "cushion", "padding", "strap", "straps", "ergonomics"],
    "installation": ["install", "installation", "installed", "setup", "set up", "assembly", "assemble",
                     "instructions"],
    "performance": ["performance", "speed", "performs", "suction", "processing", "power"],
    "shipping": ["shipping", "delivery", "delivered", "arrived", "packaging", "packed", "package"],
    "design": ["design", "looks", "style", "color", "colour", "appearance"],
    "waterproof": ["waterproof", "water resistant", "water-resistant", "rain", "splash"],
    "cleaning": ["cleaning", "clean", "dishwasher", "washing", "wash"],
    "heat": ["heat", "temperature", "warm", "cooling"],
    "connectivity": ["bluetooth", "wifi", "wi-fi", "connection", "connectivity", "pairing", "signal"],
}

# Natural words to use when *asking* about an aspect (used by the eval/synthetic generators).
ASPECT_NOUNS: Dict[str, List[str]] = {
    "battery": ["battery", "battery life"],
    "fit_size": ["size", "sizing"],
    "durability": ["durability", "build quality"],
    "price_value": ["price", "value"],
    "sound": ["sound", "audio"],
    "screen": ["screen", "display"],
    "noise": ["noise", "humming"],
    "comfort": ["comfort", "padding"],
    "installation": ["installation", "setup"],
    "performance": ["performance", "speed"],
    "shipping": ["shipping", "delivery"],
    "design": ["design", "style"],
    "waterproof": ["waterproof", "rain protection"],
    "cleaning": ["cleaning", "washing"],
    "heat": ["heat", "temperature"],
    "connectivity": ["bluetooth", "connectivity"],
}

ASPECT_LABEL: Dict[str, str] = {
    "battery": "Battery", "fit_size": "Fit and size", "durability": "Durability / build quality",
    "price_value": "Price and value", "sound": "Sound", "screen": "Screen", "noise": "Noise",
    "comfort": "Comfort", "installation": "Installation / setup", "performance": "Performance",
    "shipping": "Shipping and packaging", "design": "Design", "waterproof": "Water resistance",
    "cleaning": "Cleaning", "heat": "Heat", "connectivity": "Connectivity",
}

# Cue words that also tell us the aspect on their own ("It's sturdy." -> durability).
IMPLIES: Dict[str, str] = {
    "sturdy": "durability", "flimsy": "durability", "durable": "durability", "broke": "durability",
    "broken": "durability", "breaks": "durability", "fell_apart": "durability", "falls_apart": "durability",
    "falling_apart": "durability", "cracked": "durability", "torn": "durability", "tore": "durability",
    "quiet": "noise", "noisy": "noise", "loud": "noise", "silent": "noise",
    "comfortable": "comfort", "uncomfortable": "comfort", "comfy": "comfort",
    "waterproof": "waterproof", "leak": "waterproof", "leakage": "waterproof", "leaks": "waterproof", "leaking": "waterproof", "leaked": "waterproof",
    "overpriced": "price_value", "expensive": "price_value", "affordable": "price_value",
    "bargain": "price_value",
    "tinny": "sound", "muffled": "sound", "distorted": "sound", "crackling": "sound",
    "blurry": "screen", "dim": "screen",
    "laggy": "performance", "sluggish": "performance", "underpowered": "performance", "lag": "performance",
    "overheats": "heat", "overheating": "heat",
    "stains": "cleaning",
    "disconnects": "connectivity", "unstable": "connectivity",
    "too_big": "fit_size", "too_small": "fit_size", "too_large": "fit_size", "too_tight": "fit_size",
    "too_loose": "fit_size", "fits": "fit_size",
}

_STRONG_POS = """great good excellent love loved loves perfect perfectly amazing awesome solid sturdy durable
comfortable comfy quick quiet silent easy simple straightforward impressed happy best bright sharp clear crisp
vivid rich reliable terrific fantastic smooth snappy powerful affordable bargain stable seamless sleek stylish
beautiful lightweight ergonomic waterproof responsive pleased satisfied recommend superb stellar flawless
effortless""".split()
_WEAK_POS = "fit fits well nice worth fast".split()

_STRONG_NEG = """bad poor poorly terrible awful horrible broke broken breaks flimsy cheap weak loud noisy
disappointed disappointing worst useless died dies dead dying fails failed failure issue issues problem
problems overpriced expensive waste stopped cracked tore torn leaks leaking leaked overheats overheating
defective refund uncomfortable bulky clunky ugly tinny muffled distorted crackling static dim blurry laggy lag
sluggish underpowered confusing complicated damaged delayed missing disconnects drops unstable painful sticky
stains faulty unreliable junk garbage scratched fell_apart falls_apart falling_apart too_big too_small
too_large too_tight too_loose""".split()
_WEAK_NEG = "slow hard short late heavy hot returned".split()

POS: Dict[str, int] = {**{w: 2 for w in _STRONG_POS}, **{w: 1 for w in _WEAK_POS}}
NEG: Dict[str, int] = {**{w: 2 for w in _STRONG_NEG}, **{w: 1 for w in _WEAK_NEG}}

_MULTI = ["fell apart", "falls apart", "falling apart", "too big", "too small", "too large", "too tight",
          "too loose"]
_NEGATORS = {"not", "no", "never", "without", "hardly", "barely", "cannot", "cant", "nothing"}

_ASPECT_RE: Dict[str, "re.Pattern[str]"] = {
    a: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in sorted(ks, key=len, reverse=True)) + r")\b")
    for a, ks in ASPECTS.items()
}
_TOKEN = re.compile(r"[a-z_']+")
_TOKEN_WITH_COMMA = re.compile(r"[a-z_']+|,")
_SENT = re.compile(r"[^.!?\n]+[.!?]*")
_CLAUSE_SPLIT = re.compile(r"\bbut\b|\bhowever\b|\balthough\b|;|, yet\b")


@dataclass
class AspectMention:
    stance: int   # +1 praise, -1 complaint, 0 mentioned without a clear opinion
    quote: str    # verbatim sentence from the review (a real substring of the review text)


# Words that only make sense in a QUESTION ("how long does it last?", "is it cheap?"). They are kept apart
# from IMPLIES so the rule-based baseline tagger (and the eval numbers) stay exactly as they were.
QUESTION_CUES: Dict[str, str] = {
    "last": "durability", "lasts": "durability", "lasting": "durability", "lifespan": "durability",
    "longevity": "durability", "wear": "durability", "wears": "durability",
    "taste": "performance", "tastes": "performance", "tasting": "performance", "flavor": "performance",
    "flavour": "performance", "smell": "performance", "smells": "performance",
    "cheap": "price_value", "cheaper": "price_value", "costly": "price_value", "pricey": "price_value",
    "afford": "price_value", "worth": "price_value", "expensive": "price_value", "affordable": "price_value",
}

_NEG_WORDS = r"(complain\w*|complaints?|problems?|issues?|negatives?|cons|downsides?|drawbacks?|weaknesses?)"
_POS_WORDS = r"(pros|positives?|upsides?|advantages?|strengths?|good things)"
_GENERAL = r"\b(what|which|any|main|common|biggest|top|list|why|most)\b"
# "issues with the water flow" names one specific thing -> not an overview question
_SPECIFIC = re.compile(r"\b(complain\w*|problems?|issues?)\s+(with|about|in|on|of)\s+(?!it\b|this\b|that\b|them\b|"
                       r"the product\b|this product\b|the item\b)\w+")


def overview_intent(question: str) -> str:
    """'neg' for "what do people complain about?", 'pos' for "what do people like?", 'both' for
    "pros and cons?", else ''. Only used when the question names no topic. It needs a general framing
    word (what / any / main / why ...), so "does the reset issue happen?" or "does it look like the
    picture?" are NOT overview questions."""
    q = question.lower()
    neg = bool(re.search(_GENERAL, q) and re.search(r"\b" + _NEG_WORDS + r"\b", q) and not _SPECIFIC.search(q))
    neg = neg or bool(re.search(r"\bwhat'?s wrong with (it|this|them)\b|\bwhy (do|did|would) (people|customers|buyers) return\b", q))
    pos = bool(re.search(r"\b" + _POS_WORDS + r"\b", q))
    pos = pos or bool(re.search(r"\b(what|which)\b[^?]*\b(people|reviewers|customers|buyers|users|they)\b[^?]*\b(like|love|praise)\w*\b", q))
    pos = pos or bool(re.search(r"\bwhat'?s good about\b|\bwhy do (people|customers|buyers) (like|love)\b|\bwhat do (you|people) like\b", q))
    if neg and pos:
        return "both"
    return "neg" if neg else "pos" if pos else ""


def question_topics(question: str) -> List[str]:
    """Topics a question asks about: the normal topic words plus the question-only cue words."""
    found = detect_aspects(question)
    for t in _tokens(_norm(question)):
        a = QUESTION_CUES.get(t)
        if a and a not in found:
            found.append(a)
    return found


def _norm(text: str) -> str:
    c = text.lower().replace("’", "'")
    for ph in _MULTI:
        c = c.replace(ph, ph.replace(" ", "_"))
    return c


def _tokens(norm_clause: str) -> List[str]:
    return _TOKEN.findall(norm_clause)


def detect_aspects(text: str) -> List[str]:
    """Aspects mentioned in `text`, in order of first appearance."""
    c = _norm(text)
    found: List[Tuple[int, str]] = []
    for a, rx in _ASPECT_RE.items():
        m = rx.search(c)
        if m:
            found.append((m.start(), a))
    toks = _tokens(c)
    seen = {a for _, a in found}
    for i, t in enumerate(toks):
        a = IMPLIES.get(t)
        if a and a not in seen:
            seen.add(a)
            found.append((10_000 + i, a))
    found.sort()
    return [a for _, a in found]


_DETAIL_CUES = ("have a", "has a", "come with", "comes with", "include", "compatible", "support", "port",
                "cable", "how long", "how many", "how much", "what size", "weigh", "dimension", "warranty",
                "material", "made of", "which model", "what model")


def is_opinion_question(question: str) -> bool:
    """True if the user wants the overall opinion about an aspect ("how is the battery?").
    False for detail questions ("does it have a USB-C port?", "will it fit a 15 inch laptop?"),
    which must be answered from specific review sentences instead of an opinion count.
    Pass the question WITHOUT the product title (titles contain digits like 'X100')."""
    q = question.lower()
    if re.search(r"\b(last|lasts|lasting|lifespan)\b", q):      # "how long does it last?" is about durability
        return True
    return not (any(c in q for c in _DETAIL_CUES) or re.search(r"\d", q))


def polarity(clause: str) -> int:
    """Signed strength of opinion in a clause. Negation within 3 tokens flips a cue."""
    toks = _TOKEN_WITH_COMMA.findall(_norm(clause))
    score = 0
    for i, t in enumerate(toks):
        w = POS.get(t, 0) - NEG.get(t, 0)
        if not w:
            continue
        negated = False
        for x in reversed(toks[max(0, i - 3):i]):
            if x == ",":                      # negation does not cross a comma
                break
            if x in _NEGATORS or x.endswith("n't"):
                negated = True
                break
        score += -w if negated else w
    return score


_ABBREV = {"vs", "etc", "eg", "ie", "approx", "no", "inc", "mr", "mrs", "ms", "dr", "st", "co", "ltd", "oz", "lb",
           "lbs", "ft", "in", "min", "max", "avg", "est", "fig", "jr", "sr"}
_BOUNDARY = re.compile(r"[.!?]+(?=\s|$|<)|\n+|(?:<br\s*/?>\s*)+", re.I)
_BR = re.compile(r"<br\s*/?>", re.I)


def sentence_spans(text: str) -> Iterator[Tuple[int, int]]:
    """Sentence-sized spans (start, end) of `text`. A full stop does not end a sentence after an abbreviation
    such as "vs." or "approx.", decimals like 3.5 stay in one piece, and HTML line breaks (<br />, common in
    Amazon review text) end a sentence and are never part of one."""
    cuts: List[Tuple[int, int]] = []          # (end of this sentence, start of the next)
    for m in _BOUNDARY.finditer(text):
        if text[m.start()] == "<":            # a run of <br /> tags: cut before it, resume after it
            cuts.append((m.start(), m.end()))
            continue
        if text[m.start()] == ".":
            j = m.start()
            while j > 0 and (text[j - 1].isalpha() or text[j - 1] == "."):
                j -= 1
            word = text[j:m.start()].lower().replace(".", "")
            if m.end() - m.start() == 1 and word in _ABBREV and m.end() < len(text) and not text[m.start() + 1:m.start() + 2] == "\n":
                continue
        cuts.append((m.end(), m.end()))
    cuts.append((len(text), len(text)))
    start = 0
    for end, nxt in cuts:
        if end > start:
            seg = text[start:end]
            s_ = start + len(seg) - len(seg.lstrip())
            e_ = end - (len(seg) - len(seg.rstrip()))
            if e_ > s_:
                yield s_, e_
        start = max(start, nxt)


_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")


def clean_quote(quote: str, max_chars: Optional[int] = None) -> str:
    """Make a stored quote presentable while keeping it a verbatim substring of the review (citation checks
    still pass): drop Amazon video tags, keep the longest piece between HTML line breaks (indexes built before
    the splitter knew about <br />), and if the quote was cut at the length limit, end it at the last whole word."""
    q = quote
    m = _VIDEO.search(q)
    while m:                                   # keep the longest text piece around video tags
        parts = [p.strip() for p in _VIDEO.split(q) if p.strip()]
        q = max(parts, key=len) if parts else q
        m = _VIDEO.search(q)
    if _BR.search(q):
        parts = [p.strip() for p in _BR.split(q) if p.strip()]
        q = max(parts, key=len) if parts else q
    if max_chars and len(quote) >= max_chars - 1 and quote[-1].isalnum() and q and " " in q:
        q = q[: q.rfind(" ")].rstrip(" ,;:-")
    return q


def annotate(text: str, max_quote_chars: int = 300) -> Dict[str, AspectMention]:
    """One result per aspect per review: net stance across clauses + a verbatim quote."""
    per: Dict[str, List[Tuple[int, Tuple[int, int]]]] = defaultdict(list)
    for s, e in sentence_spans(text):
        for clause in _CLAUSE_SPLIT.split(text[s:e]):
            asp = detect_aspects(clause)
            if not asp:
                continue
            sc = polarity(clause)
            for a in asp:
                per[a].append((sc, (s, e)))
    out: Dict[str, AspectMention] = {}
    for a, items in per.items():
        net = sum((sc > 0) - (sc < 0) for sc, _ in items)
        stance = 1 if net > 0 else -1 if net < 0 else 0
        pool = [it for it in items if (it[0] > 0) - (it[0] < 0) == stance] or items
        _, (s, e) = max(pool, key=lambda it: abs(it[0]))
        quote = text[s:e]
        if len(quote) > max_quote_chars:
            cut = quote[:max_quote_chars]
            quote = cut[:cut.rfind(" ")] if " " in cut else cut
        out[a] = AspectMention(stance, quote)
    return out
