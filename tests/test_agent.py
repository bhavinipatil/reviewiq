from reviewqa.agent import ProductQAAgent
from reviewqa.aggregate import summarize_aspect
from reviewqa.llm import FallbackChain, FlakyLLM, SimLLM
from reviewqa.metrics import MetricsLog


def _covered(synth, min_mentions=8):
    return [(a, asp) for (a, asp), t in synth.truth.items() if t["mentions"] >= min_mentions]


def test_never_invents_mentions_and_counts_are_close(synth, corpus):
    """Detected mentions can only be <= truth (we never see aspects that were not written)."""
    tot_truth = tot_found = 0
    for (asin, asp), t in synth.truth.items():
        s = summarize_aspect(corpus, asin, asp)
        assert s.mentions <= t["mentions"] + 1       # tiny slack: filler sentences never contain keywords
        tot_truth += t["mentions"]
        tot_found += s.mentions
    assert tot_found / tot_truth > 0.95               # mention recall


def test_abstains_on_aspect_nobody_mentioned(synth, corpus, agent):
    asin = synth.products[0].asin
    never = [a for a in ["sound", "screen", "noise", "comfort", "heat", "cleaning", "waterproof", "shipping"]
             if synth.truth.get((asin, a), {"mentions": 0})["mentions"] == 0][0]
    q = f"How is the {never.replace('_', ' ')} on the {synth.products[0].title}?"
    ans = agent.ask(q)
    assert ans.abstained and "don't" in ans.text.lower() and ans.cost == 0


def test_every_citation_is_verbatim(synth, corpus, agent):
    for asin, asp in _covered(synth)[:40]:
        title = corpus.products[asin].title
        ans = agent.ask(f"How is the {asp.replace('_', ' ')} on the {title}?", use_cache=False)
        assert ans.grounded
        for c in ans.citations:
            assert corpus.verify_quote(c["review_id"], c["quote"])


def test_fabricated_quote_fails_verification(corpus):
    rid = corpus.reviews[0].id
    assert corpus.verify_quote(rid, corpus.reviews[0].text[:20])
    assert not corpus.verify_quote(rid, "This quote was never written by anyone.")
    assert not corpus.verify_quote("no-such-id", "x")


def test_second_question_hits_cache_and_costs_nothing(synth, corpus, agent):
    asin, asp = _covered(synth)[0]
    t = corpus.products[asin].title
    n = asp.replace("_", " ")
    a1 = agent.ask(f"How is the {n} on the {t}?")
    a2 = agent.ask(f"how is the {n} on the {t}")
    assert not a1.cache_hit and a2.cache_hit and a2.cost == 0 and a2.text == a1.text


def test_cache_never_crosses_products(synth, corpus, agent):
    (a1, asp), (a2, _) = _covered(synth)[0], _covered(synth)[-1]
    if a1 == a2:
        return
    n = asp.replace("_", " ")
    agent.ask(f"How is the {n} on the {corpus.products[a1].title}?")
    other = agent.ask(f"How is the {n} on the {corpus.products[a2].title}?")
    assert not other.cache_hit


def test_unknown_product_asks_for_clarification(agent):
    ans = agent.ask("is it any good?")
    assert ans.needs_clarification and "Which product" in ans.text


def test_provider_outage_falls_back_and_still_answers(synth, corpus):
    bad, good = FlakyLLM("down", always_fail=True), SimLLM("ok", 1.0, 1.0)
    tiers = {"small": FallbackChain([bad, good]), "large": FallbackChain([bad, good])}
    ag = ProductQAAgent(corpus, None, tiers, metrics=MetricsLog())
    asin, asp = _covered(synth)[0]
    ans = ag.ask(f"How is the {asp.replace('_', ' ')} on the {corpus.products[asin].title}?")
    assert ans.fallback_used and ans.provider == "sim" and ans.grounded


def test_llm_that_invents_numbers_is_rejected_and_escalated(synth, corpus):
    liar = FlakyLLM("liar", text="All 9999 reviewers love it [42].")
    tiers = {"small": FallbackChain([liar]), "large": FallbackChain([liar])}
    ag = ProductQAAgent(corpus, None, tiers, metrics=MetricsLog())
    asin, asp = _covered(synth)[0]
    ans = ag.ask(f"How is the {asp.replace('_', ' ')} on the {corpus.products[asin].title}?")
    assert "9999" not in ans.text                         # grounded draft returned instead
    assert any("rejected" in t for t in ans.trace)
    assert any("escalate" in t or "large" in t for t in ans.trace) or liar.calls == 2


def test_detail_question_is_not_answered_with_an_opinion_summary(synth, corpus, agent):
    asin, asp = _covered(synth)[0]
    ans = agent.ask(f"Does the {asp.replace('_', ' ')} on the {corpus.products[asin].title} have a usb c port?")
    assert "reviewers praise it" not in ans.text
    assert any("detail question" in t for t in ans.trace)


def test_hard_question_routes_to_large(synth, corpus, agent):
    asin, _ = _covered(synth)[0]
    ans = agent.ask(f"Why should I pick the {corpus.products[asin].title} compared to others, explain the battery, "
                    f"size and price trade-offs?", use_cache=False)
    assert ans.route == "large"


def test_complaints_overview_lists_top_topics_with_verbatim_quotes(synth, corpus, agent):
    asin = synth.products[0].asin
    ans = agent.ask("What do people complain about?", asin=asin, use_cache=False)
    assert "overview question" in " ".join(ans.trace)
    if not ans.abstained:
        assert ans.text.startswith("Most common complaints:")
        assert ans.grounded and ans.citations
        for c in ans.citations:
            assert corpus.verify_quote(c["review_id"], c["quote"])
            assert c["stance"] == -1


def test_praise_overview(synth, corpus, agent):
    asin = synth.products[0].asin
    ans = agent.ask("What do people like about it?", asin=asin, use_cache=False)
    if not ans.abstained:
        assert ans.text.startswith("Most common praise:")
        assert all(c["stance"] == 1 for c in ans.citations)


def test_pros_and_cons_lists_both_with_correct_citation_numbers(synth, corpus, agent):
    import re
    ans = agent.ask("What are the pros and cons?", asin=synth.products[0].asin, use_cache=False)
    if ans.abstained:
        return
    assert "Most common praise:" in ans.text and "Most common complaints:" in ans.text
    markers = [int(m) for m in re.findall(r"\[(\d+)\]", ans.text)]
    assert markers == list(range(1, len(ans.citations) + 1))           # [1],[2],... in order, no duplicates
    assert [c["n"] for c in ans.citations] == markers


def test_specific_issue_is_not_answered_with_an_overview(synth, agent):
    ans = agent.ask("Any issues with the water flow?", asin=synth.products[0].asin, use_cache=False)
    assert "overview question" not in " ".join(ans.trace)


def test_overview_never_quotes_the_same_sentence_twice():
    from reviewqa.aggregate import AspectSummary, Evidence
    from reviewqa.answer import build_overview
    shared = Evidence("r1", "Knockoffs slowed the water flow.", -1, 2.0, 1.0)
    other = Evidence("r2", "Stopped working after a month.", -1, 1.0, 1.0)
    a = AspectSummary("durability", "A", 400, 60, 10, 30, 20, 0.3, "negative", evidence_neg=[shared, other])
    b = AspectSummary("performance", "A", 400, 200, 150, 25, 25, 0.8, "positive", evidence_neg=[shared])
    text, cites, _ = build_overview([a, b], "neg")
    quotes = [c["quote"] for c in cites]
    assert len(quotes) == len(set(quotes)) and text.count(shared.quote) == 1


def test_question_topics_use_words_first_and_model_only_as_fallback(corpus):
    class FakeTagger:
        calls = 0

        def tag_sentences(self, sents):
            FakeTagger.calls += 1
            return [{"durability": (1, 0.9)}]
    old = corpus.question_tagger
    corpus.question_tagger = FakeTagger()
    try:
        assert corpus.question_aspects("Is it easy to install?") == ["installation"]   # words found: model not asked
        assert FakeTagger.calls == 0
        assert corpus.question_aspects("Does it hold up over time?") == ["durability"]  # words found nothing
        assert FakeTagger.calls == 1
    finally:
        corpus.question_tagger = old


def test_overview_question_is_never_sent_to_the_model(corpus):
    class AlwaysPerformance:
        def tag_sentences(self, sents):
            return [{"performance": (1, 0.9)}]
    old = corpus.question_tagger
    corpus.question_tagger = AlwaysPerformance()
    try:
        assert corpus.question_aspects("What's wrong with it?") == []
        assert corpus.question_aspects("Does it hold up over time?") == ["performance"]
    finally:
        corpus.question_tagger = old
