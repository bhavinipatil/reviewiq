"""The question-answering agent. Every decision is recorded in `Answer.trace`.

Flow:
  1. resolve the product (from the question text, or ask the user which one)
  2. detect aspects ("battery", "fit", ...)
  3. semantic cache lookup  (scope = product + aspects)
  4. route to the small or large model
  5. aspects found  -> count opinions across ALL reviews that mention them, abstain if too few
     no aspect      -> hybrid retrieval, retry once with a rewritten query, abstain if no overlap
  6. verify every citation is a verbatim quote from a real review
  7. optional LLM rewrite (small tier, escalate to large, provider fallback), accepted only if it
     passes the validator; otherwise the grounded draft is returned
  8. log cost / latency / route to the metrics store and fill the cache
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .aggregate import rerank_evidence, summarize_aspect
from .answer import SYSTEM_PROMPT, build_draft, build_overview, build_prompt, validate_llm_text
from .aspects import ASPECT_LABEL, ASPECTS, is_opinion_question, overview_intent, sentence_spans
from .cache import SemanticCache
from .config import Config
from .corpus import Corpus
from .llm import FallbackChain, LLMError
from .metrics import MetricsLog
from .retrieval import content_tokens, tokenize
from .router import Router
from .session import SessionStore, resolve_followup


@dataclass
class Answer:
    text: str
    asin: Optional[str] = None
    product: str = ""
    aspects: List[dict] = field(default_factory=list)
    citations: List[dict] = field(default_factory=list)
    route: str = ""
    cache_hit: bool = False
    latency_ms: float = 0.0
    cost: float = 0.0
    baseline_cost: float = 0.0     # cost if the large model had answered, with no cache
    in_tokens: int = 0
    out_tokens: int = 0
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    abstained: bool = False
    grounded: bool = True
    needs_clarification: bool = False
    trace: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    kind: str = ""        # summary | overview_neg | overview_pos | overview_both | freeform | compare | clarify

    def to_dict(self) -> dict:
        return asdict(self)


def question_kind(aspects: List[str], key_text: str) -> str:
    """How a question is answered: 'summary' (opinion counts per topic), 'overview_neg' / 'overview_pos'
    (rank all topics), or 'freeform' (specific review sentences). Shared with the question eval so the
    eval measures exactly what the agent does."""
    if aspects and is_opinion_question(key_text):
        return "summary"
    if not aspects and overview_intent(key_text):
        return "overview_" + overview_intent(key_text)       # overview_neg | overview_pos | overview_both
    return "freeform"


class ProductQAAgent:
    def __init__(self, corpus: Corpus, cache: Optional[SemanticCache] = None,
                 tiers: Optional[Dict[str, FallbackChain]] = None, router: Optional[Router] = None,
                 metrics: Optional[MetricsLog] = None, cfg: Optional[Config] = None):
        self.corpus = corpus
        self.cfg = cfg or corpus.cfg
        self.cache, self.tiers = cache, tiers
        self.router = router or Router()
        self.metrics = metrics
        self.sessions = SessionStore()

    # ------------------------------------------------------------------ public
    def ask(self, question: str, asin: Optional[str] = None, use_cache: bool = True,
            session_id: Optional[str] = None) -> Answer:
        """session_id (optional) turns on follow-up questions: the product and, for short follow-ups like
        "why?", the topics of the previous question are carried over (and noted in the trace)."""
        state = self.sessions.get(session_id) if (session_id and self.sessions is not None) else None
        ans = self._ask(question, asin, use_cache, state)
        if session_id and self.sessions is not None and ans.asin:
            self.sessions.set(session_id, ans.asin, ans.topics)
        return ans

    def compare(self, question: str, asins: List[str]) -> Answer:
        """Topic-by-topic comparison of two products, with a significance check (see compare.py)."""
        from .compare import compare as _compare
        t0 = time.perf_counter()
        asins = list(dict.fromkeys(asins))
        bad = [a for a in asins if a not in self.corpus.products]
        if len(asins) < 2 or bad:
            return self._finish(Answer("Give two known product ids to compare." + (f" Unknown: {bad}" if bad else ""),
                                       needs_clarification=True, kind="clarify"), t0, question)
        titles = " ".join(self.corpus.products[a].title for a in asins)
        topics = self.corpus.question_aspects(self._strip_title(question, titles))
        text, cites, rows = _compare(self.corpus, asins, topics, self.cfg)
        ans = Answer(text, ",".join(asins), " | ".join(self.corpus.products[a].title for a in asins), rows, cites,
                     route="compare", abstained=not rows, topics=[r["topic"] for r in rows], kind="compare")
        ans.grounded = all(self.corpus.verify_quote(c["review_id"], c["quote"]) for c in cites)
        ans.trace = [("topics from question: " if topics else "no topic in question -> best-covered topics: ")
                     + ", ".join(ans.topics),
                     "citations verified verbatim" if ans.grounded else "citation check FAILED",
                     "no model call needed: comparison is computed from counts"]
        return self._finish(ans, t0, question)

    def decide(self, needs: str, asin: Optional[str] = None, asins: Optional[List[str]] = None, k: int = 3):
        """'Help me decide' (see decide.py): recommend one of a few products for the shopper's needs, with a
        self-check of every sentence. Returns a decide.Decision."""
        from .decide import DecisionAgent
        if getattr(self, "_decider", None) is None:
            import os
            from .catalog import load_product_types
            types = load_product_types(os.environ.get("REVIEWQA_META")) if os.environ.get("REVIEWQA_META") else {}
            self._decider = DecisionAgent(self.corpus, (self.tiers or {}).get("large"), self.cfg, types)
        d = self._decider.decide(needs, asin, asins, k)
        if self.metrics is not None:
            ok = not d.check.get("final_problems") and not d.check.get("facts_failed")
            self.metrics.log(asin=d.pick, question=needs, route="decide", cache_hit=False, latency_ms=d.latency_ms,
                             cost=0.0, baseline_cost=0.0, in_tokens=0, out_tokens=0,
                             provider="llm" if d.writer.startswith("llm") else "template", model="", fallback=False,
                             grounded=ok, abstained=d.pick is None, n_aspects=len(d.needs))
        return d

    def _ask(self, question: str, asin: Optional[str], use_cache: bool, state: Optional[dict]) -> Answer:
        t0 = time.perf_counter()
        trace: List[str] = []
        if asin is None:
            asin = self.corpus.resolve_product(question)
            if asin:
                trace.append(f"resolved product: {asin}")
            elif state and state.get("asin"):
                asin, _, notes = resolve_followup(question, state, None, [])
                trace += notes
            else:
                trace.append("no product matched the question")
        if asin is None or asin not in self.corpus.products:
            sug = self.corpus.suggest_products(question)
            text = "Which product do you mean? Closest matches: " + "; ".join(f"{p.title} [{p.asin}]" for p in sug)
            return self._finish(Answer(text, needs_clarification=True, trace=trace, kind="clarify"), t0, question)

        product = self.corpus.products[asin]
        key_text = self._strip_title(question, product.title)      # cache key ignores the product name
        aspects = self.corpus.question_aspects(question)
        if state:
            _, aspects, notes = resolve_followup(key_text, state, asin, aspects)
            trace += notes
        kind = question_kind(aspects, key_text)
        opinion = kind == "summary"
        if aspects and not opinion:
            trace.append("detail question (not a general opinion) -> answer from specific review sentences")
        scope = (asin, tuple(sorted(aspects)) if opinion else ())
        if self.cache is not None and use_cache:
            hit = self.cache.get(key_text, scope)
            if hit is not None:
                return self._finish(replace(hit, cache_hit=True, cost=0.0, in_tokens=0, out_tokens=0,
                                            trace=trace + ["cache hit: answered with no model call"]), t0, question)

        route = self.router.decide(question, aspects)
        trace.append(f"route={route} (complexity score {self.router.score(question, aspects)})")
        if opinion:
            summaries = [summarize_aspect(self.corpus, asin, a, self.cfg) for a in aspects]
            if getattr(self.cfg, "quote_rerank", False):
                summaries = [rerank_evidence(s, f"{key_text} {ASPECT_LABEL.get(s.aspect, s.aspect)}", self.corpus.embedder)
                             for s in summaries]
                trace.append("quotes ordered by relevance to the question")
            draft, cites = build_draft(summaries)
            abstained = all(s.verdict == "not_covered" for s in summaries)
            trace.append("aspects: " + ", ".join(f"{s.aspect}={s.verdict}({s.mentions} mentions)" for s in summaries))
            aspects_out = [asdict(s) for s in summaries]
            answer_kind = "summary"
        elif kind.startswith("overview_"):
            mode = kind.split("_")[1]
            summaries = [summarize_aspect(self.corpus, asin, a, self.cfg) for a in ASPECTS]
            if getattr(self.cfg, "quote_rerank", False):
                # quotes are shown only for the top topics (others appear as bars), so only those are re-ranked
                live = [s for s in summaries if s.verdict != "not_covered"]
                top = lambda key, n: [s.aspect for s in sorted(live, key=key)[:n]]
                shown = set(top(lambda s: -s.positive, 4) + top(lambda s: -s.negative, 4))
                summaries = [rerank_evidence(s, ASPECT_LABEL.get(s.aspect, s.aspect), self.corpus.embedder)
                             if s.aspect in shown else s for s in summaries]
            if mode == "both":
                used: set = set()
                d1, c1, a1 = build_overview(summaries, "pos", used=used)
                d2, c2, a2 = build_overview(summaries, "neg", used=used)
                c2 = [{**c, "n": c["n"] + len(c1)} for c in c2]
                for c in c2:                                    # renumber [n] markers in the second block
                    d2 = d2.replace(f"[{c['n'] - len(c1)}]", f"[#{c['n']}]")
                d2 = d2.replace("[#", "[")
                draft, cites, abstained = d1 + "\n" + d2, c1 + c2, a1 and a2
            else:
                draft, cites, abstained = build_overview(summaries, mode)
            trace.append(f"overview question ({ {'neg': 'complaints', 'pos': 'praise', 'both': 'praise and complaints'}[mode] }) -> ranked all topics")
            covered = [s for s in summaries if s.verdict != "not_covered"]
            key = (lambda s: -s.positive) if mode == "pos" else (lambda s: -s.negative)
            aspects_out = [asdict(s) for s in sorted(covered, key=key)]      # every covered topic, for the UI
            answer_kind = kind
        else:
            draft, cites, abstained = self._freeform(asin, question, trace)
            aspects_out = []
            answer_kind = "freeform"

        ans = Answer(draft, asin, product.title, aspects_out, cites, route=route, abstained=abstained,
                     topics=list(aspects), kind=answer_kind)
        ans.grounded = all(self.corpus.verify_quote(c["review_id"], c["quote"]) for c in cites)
        trace.append("citations verified verbatim" if ans.grounded else "citation check FAILED")
        ans.trace = trace
        if self.tiers and not abstained:
            self._rewrite(ans, question, draft, route)
        else:
            trace.append("no model call needed" if abstained else "no LLM configured: grounded draft returned")
        if self.cache is not None and use_cache and ans.grounded:
            self.cache.put(key_text, scope, ans)
        return self._finish(ans, t0, question)

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _strip_title(question: str, title: str) -> str:
        tt = set(tokenize(title))
        return " ".join(w for w in tokenize(question) if w not in tt)

    def _rewrite(self, ans: Answer, question: str, draft: str, route: str) -> None:
        prompt = build_prompt(question, ans.product, draft)
        order = [route] + (["large"] if route == "small" else [])
        first = True
        for tier in order:
            chain = self.tiers.get(tier)
            if chain is None:
                continue
            try:
                res = chain.generate(prompt, SYSTEM_PROMPT, self.cfg.max_tokens)
            except LLMError as e:
                ans.trace.append(f"{tier} tier failed: {e}")
                continue
            ans.cost += res.cost
            ans.in_tokens += res.in_tokens
            ans.out_tokens += res.out_tokens
            if first:
                big = self.tiers.get("large", chain)
                ans.baseline_cost = big.estimate(res.in_tokens, res.out_tokens)
                first = False
            ans.provider, ans.model = res.provider, res.model
            ans.fallback_used = ans.fallback_used or res.fallback_used
            if res.fallback_used:
                ans.trace.append(f"primary provider failed; served by fallback {res.provider}/{res.model}")
            if validate_llm_text(res.text, draft, len(ans.citations)):
                ans.text, ans.route = res.text, tier
                ans.trace.append(f"{tier} answer accepted ({res.provider}/{res.model})")
                return
            ans.trace.append(f"{tier} answer rejected by validator (unknown number or citation)")
        ans.trace.append("returning the deterministic grounded draft")

    def _freeform(self, asin: str, question: str, trace: List[str]) -> Tuple[str, List[dict], bool]:
        title_toks = set(content_tokens(self.corpus.products[asin].title))
        qtoks = [t for t in dict.fromkeys(content_tokens(question)) if t not in title_toks]

        def attempt(q: str) -> List[Tuple[int, int]]:
            out = []
            for h in self.corpus.review_index.search(q, group=asin, k=self.cfg.k_retrieve, mode="hybrid"):
                ov = len(set(qtoks) & set(content_tokens(self.corpus.reviews[h.idx].text)))
                if ov >= 1:
                    out.append((ov, h.idx))
            return out

        good = attempt(question)
        if len(good) < 2 and qtoks:
            rewritten = " ".join(qtoks)
            trace.append(f"weak evidence -> retry with rewritten query: {rewritten!r}")
            good = attempt(rewritten) or good
        if not good:
            trace.append("no review shares a content word with the question -> abstain")
            return "The reviews don't seem to cover this question.", [], True
        cites, lines, seen = [], [], set()
        dup = getattr(self.corpus, "duplicates", set())
        for _, idx in sorted(good, key=lambda x: -x[0]):
            if len(cites) == 3:
                break
            if idx in dup:
                continue
            r = self.corpus.reviews[idx]
            spans = list(sentence_spans(r.text))
            s, e = max(spans, key=lambda se: len(set(qtoks) & set(content_tokens(r.text[se[0]:se[1]]))))
            quote = r.text[s:e]
            if len(quote) > self.cfg.max_quote_chars:
                cut = quote[: self.cfg.max_quote_chars]
                quote = cut[: cut.rfind(" ")] if " " in cut else cut
            norm = " ".join(quote.lower().split())
            if norm in seen:
                continue
            seen.add(norm)
            cites.append({"n": len(cites) + 1, "review_id": r.id, "quote": quote, "stance": 0})
            lines.append(f'"{quote}" [{len(cites)}]')
        trace.append(f"free-form retrieval: {len(cites)} supporting reviews")
        return ("No single product aspect matched your question, so here is what reviewers say that is "
                "closest to it:\n   " + "\n   ".join(lines)), cites, False

    def _finish(self, ans: Answer, t0: float, question: str) -> Answer:
        ans.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        if self.metrics is not None:
            self.metrics.log(asin=ans.asin, question=question, route=ans.route, cache_hit=ans.cache_hit,
                             latency_ms=ans.latency_ms, cost=ans.cost, baseline_cost=ans.baseline_cost,
                             in_tokens=ans.in_tokens, out_tokens=ans.out_tokens, provider=ans.provider,
                             model=ans.model, fallback=ans.fallback_used, grounded=ans.grounded,
                             abstained=ans.abstained, n_aspects=len(ans.aspects))
        return ans
