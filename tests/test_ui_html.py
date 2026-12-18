"""The HTML cards: escaped text, correct numbers, and a reason shown for every quote list."""
from reviewqa import ui_html as ui

META = lambda rid: {"rating": 4, "ts": 1700000000, "verified": True, "helpful": 3}
EV = lambda rid, q, s: {"review_id": rid, "quote": q, "stance": s, "weight": 1.0, "rating": 4}


def aspect(verdict="mixed", pos=6, neg=4):
    return {"aspect": "price_value", "asin": "A", "reviews_total": 100, "mentions": 12, "positive": pos,
            "negative": neg, "neutral": 2, "w_share_pos": 0.61, "verdict": verdict, "trend": None,
            "evidence_pos": [EV("r1", "Worth every <b>penny</b>", 1), EV("r2", "Good value", 1)],
            "evidence_neg": [EV("r3", "Too expensive", -1)]}


def test_topic_card_shows_counts_quotes_reason_and_escapes_html():
    h = ui.topic_card(aspect(), META)
    assert "6 praise" in h and "4 complaints" in h and "61% positive" in h
    assert "&lt;b&gt;penny&lt;/b&gt;" in h and "<b>penny</b>" not in h          # review text can't inject HTML
    assert "other side" in h and "verified purchase" in h
    assert "How quotes are chosen" not in h          # shown once per answer by the app, not on every card


def test_negative_topic_leads_with_complaints_and_overview_can_force_it():
    h = ui.topic_card(aspect("negative"), META)
    assert h.index("Too expensive") < h.index("Worth every") and "Good value" not in h
    h2 = ui.topic_card(aspect("mixed"), META, prefer="neg")
    assert h2.index("Too expensive") < h2.index("Worth every")


def test_not_covered_card_says_so_without_quotes():
    a = aspect("not_covered"); a["mentions"] = 1
    h = ui.topic_card(a, META)
    assert "don't really cover" in h and "rq-quote" not in h


def test_compare_view_scoreboard_and_warning():
    res = {"asin": "A,B", "aspects": [
        {"topic": "price_value", "result": "A", "products": {
            "A": {"positive": 80, "negative": 20, "mentions": 110}, "B": {"positive": 30, "negative": 70, "mentions": 105}},
         "quotes": {"A": EV("r1", "Cheap and good", 1), "B": EV("r9", "Overpriced", -1)}},
        {"topic": "fit_size", "result": "too_close", "products": {
            "A": {"positive": 5, "negative": 5, "mentions": 10}, "B": {"positive": 6, "negative": 4, "mentions": 10}}}]}
    h = ui.compare_view(res, {"A": "Filter A", "B": "Filter B"}, {}, META, "different kinds")
    assert "#1 better on <b>1</b>" in h and "too close to call on <b>1</b>" in h
    assert "80%" in h and "30%" in h and "different kinds" in h
    assert "rq-quote" not in h                                   # numbers only: reviews are listed under each card


def test_empty_freeform_card_has_no_empty_quote_box():
    h = ui.freeform_card("No reviews match.", [], META)
    assert "No reviews match." in h and "rq-quote" not in h


def test_not_covered_with_zero_mentions_says_none():
    a = aspect("not_covered"); a["mentions"] = 0
    assert "none of the 100 reviews" in ui.topic_card(a, META)


def test_pros_and_cons_never_repeat_a_topic():
    a1 = aspect("positive", pos=40, neg=5); a1["aspect"] = "installation"
    a2 = aspect("mixed", pos=30, neg=25); a2["aspect"] = "price_value"
    a3 = aspect("negative", pos=2, neg=20); a3["aspect"] = "durability"
    h = ui.pros_cons([a1, a2, a3], META)
    strengths, weaknesses = h.split("Weaknesses")[0], h.split("Weaknesses")[1].split("Every topic")[0]
    assert "Installation" in strengths and "Price and value" in strengths
    assert "Durability" in weaknesses and "Installation" not in weaknesses and "Price and value" not in weaknesses


def test_few_opinions_are_marked_too_few_to_judge():
    assert "too few to judge" in ui.share_text(2, 0) and "100%" in ui.share_text(2, 0)
    assert "too few" not in ui.share_text(60, 20) and "75%" in ui.share_text(60, 20)
    res = {"asin": "A,B", "aspects": [{"topic": "installation", "result": "too_close", "products": {
        "A": {"positive": 70, "negative": 27, "mentions": 117}, "B": {"positive": 2, "negative": 0, "mentions": 4}}}]}
    h = ui.compare_view(res, {"A": "GE", "B": "Waterdrop"}, {}, META, review_counts={"A": 400, "B": 31})
    assert "#2 has only 31 reviews" in h and "400 reviews" in h and "too few to judge" in h


def test_summary_card_has_sentence_bar_and_no_quotes():
    a = aspect("positive", pos=72, neg=7)
    h = ui.summary_card(a)
    assert "72 of 79 opinions are positive" in h and "rq-bar" in h and "rq-quote" not in h
    assert "split" in ui.summary_sentence(aspect("mixed", pos=26, neg=31))
    assert "unhappy" in ui.summary_sentence(aspect("negative", pos=2, neg=20))


def test_compare_cards_hold_numbers_only_and_split_per_topic():
    res = {"asin": "A,B", "aspects": [{"topic": "price_value", "result": "too_close", "products": {
        "A": {"positive": 50, "negative": 40, "mentions": 95}, "B": {"positive": 45, "negative": 44, "mentions": 92}},
        "evidence": {"A": {"pos": [EV("a1", "Great value", 1)], "neg": [EV("a3", "Pricey", -1)]},
                     "B": {"pos": [EV("b1", "Fair price", 1)], "neg": [EV("b2", "Too costly", -1)]}}}]}
    head, cards = ui.compare_parts(res, {"A": "A", "B": "B"}, {}, META)
    assert [t for t, _ in cards] == ["price_value"]
    card = cards[0][1]
    assert "56%" in card and "51%" in card and "5 just mention it" in card and "3 just mention it" in card
    assert "Great value" not in card and "rq-quote" not in card
    assert ui.compare_view(res, {"A": "A", "B": "B"}, {}, META) == head + card


def test_mention_line_adds_up():
    a = aspect("positive", pos=70, neg=27); a.update(mentions=117, neutral=20, reviews_total=400, aspect="installation")
    line = ui.mention_line(a)
    assert line.startswith("117 of this product's 400 reviews talk about") and "70 praise, 27 complaints, 20 just mention it" in line
    assert "no clear opinion" not in ui.summary_card(a) and "just mention it" in ui.summary_card(a)
