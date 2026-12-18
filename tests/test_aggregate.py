from reviewqa.aggregate import summarize_aspect
from reviewqa.config import Config
from reviewqa.corpus import Corpus
from reviewqa.embeddings import get_embedder
from reviewqa.schema import Product, Review

DAY = 86400


def make_corpus(stances, helpful=None, verified=False):
    """One product, one review per entry in `stances` (+1 praise / -1 complaint), one every 30 days."""
    reviews = [Review(id=f"r{i}", asin="A", text="The battery is great." if s > 0 else "The battery is terrible.",
                      helpful=(helpful[i] if helpful else 0), verified=verified, ts=1_600_000_000 + i * 30 * DAY)
               for i, s in enumerate(stances)]
    return Corpus([Product("A", "Test product")], reviews, get_embedder("hash"), Config())


def test_counts_and_verdict():
    s = summarize_aspect(make_corpus([1] * 8 + [-1] * 2), "A", "battery")
    assert (s.mentions, s.positive, s.negative) == (10, 8, 2) and s.verdict == "positive"


def test_too_few_mentions_means_not_covered():
    s = summarize_aspect(make_corpus([1, 1]), "A", "battery")
    assert s.verdict == "not_covered" and s.mentions == 2


def test_helpful_votes_can_outweigh_raw_counts():
    # 6 unhelpful praises vs 4 complaints with 100 helpful votes each: weighted opinion is negative
    helpful = [0] * 6 + [100] * 4
    s = summarize_aspect(make_corpus([1] * 6 + [-1] * 4, helpful), "A", "battery")
    assert s.positive > s.negative and s.verdict == "negative"


def test_trend_detects_a_real_shift_in_both_directions():
    worse = summarize_aspect(make_corpus([1] * 12 + [-1] * 12), "A", "battery")
    better = summarize_aspect(make_corpus([-1] * 12 + [1] * 12), "A", "battery")
    assert worse.trend and "more complaints" in worse.trend
    assert better.trend and "fewer complaints" in better.trend


def test_no_trend_for_steady_or_noisy_opinion():
    assert summarize_aspect(make_corpus([1, -1] * 12), "A", "battery").trend is None
    assert summarize_aspect(make_corpus([1, 1, -1, 1, -1, 1, 1, -1, 1]), "A", "battery").trend is None


def test_recency_weighting_prefers_newer_reviews():
    # equal counts, but the complaints are the newest reviews: weighted share must be below 50%
    s = summarize_aspect(make_corpus([1] * 12 + [-1] * 12), "A", "battery")
    assert s.positive == s.negative and s.w_share_pos < 0.5


def test_rerank_puts_on_topic_quotes_first_and_keeps_counts():
    from reviewqa.aggregate import AspectSummary, Evidence, rerank_evidence
    from reviewqa.embeddings import get_embedder
    off = Evidence("r1", "Best seller with great reviews overall.", 1, 9.0, 5)      # high weight, off-topic
    on = Evidence("r2", "Great price, worth the money.", 1, 1.0, 5)
    s = AspectSummary("price_value", "A", 100, 10, 2, 1, 7, 0.6, "mixed", evidence_pos=[off, on])
    out = rerank_evidence(s, "Is it worth the price? money", get_embedder("hash"))
    assert out.evidence_pos[0].review_id == "r2" and len(out.evidence_pos) == 2
    assert (out.positive, out.negative, out.mentions) == (2, 1, 10)


def test_exact_duplicate_reviews_count_once_and_same_sentence_shows_once():
    from reviewqa.aggregate import summarize_aspect
    from reviewqa.corpus import Corpus
    from reviewqa.embeddings import get_embedder
    from reviewqa.schema import Product, Review
    from reviewqa.tagger import RuleTagger
    p = Product("A", "Test filter")
    reviews = [Review("A-0", "A", "The price is great.", rating=5, ts=100),
               Review("A-1", "A", "The price is great.", rating=5, ts=100),      # exact copy (variant listing)
               Review("A-2", "A", "The price is great.", rating=4, ts=200),      # another person, same words
               Review("A-3", "A", "The price is terrible.", rating=1, ts=300)]
    c = Corpus([p], reviews, get_embedder("hash"), tagger=RuleTagger())
    s = summarize_aspect(c, "A", "price_value")
    assert c.duplicates == {1} and s.reviews_total == 3
    assert s.positive == 2 and s.negative == 1                    # the copy is not counted, the other person is
    assert [e.quote for e in s.evidence_pos] == ["The price is great."]
