import pytest

from reviewqa.aspects import annotate, detect_aspects, is_opinion_question

CASES = [
    ("The battery is great.", {"battery": 1}),
    ("The battery is terrible.", {"battery": -1}),
    ("Battery doesn't last, very disappointed.", {"battery": -1}),      # negation must not cross the comma
    ("It does not fit my 15 inch laptop.", {"fit_size": -1}),
    ("Fits perfectly and the zipper is sturdy.", {"fit_size": 1, "durability": 1}),
    ("No issues with the sound.", {"sound": 1}),                        # negated complaint = praise
    ("Sound is not bad at all.", {"sound": 1}),
    ("The zipper broke after a week, but the size is perfect.", {"durability": -1, "fit_size": 1}),
    ("Not sure what to say about the setup.", {"installation": 0}),     # mention without opinion
    ("Quiet and comfortable.", {"noise": 1, "comfort": 1}),
    ("Way too small and the price is overpriced.", {"price_value": -1, "fit_size": -1}),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_stance(text, expected):
    got = {a: m.stance for a, m in annotate(text).items()}
    assert got == expected


def test_quotes_are_verbatim_substrings():
    text = "Bought it last week. The battery is great, but the strap is terrible! Would buy again."
    for m in annotate(text).values():
        assert m.quote in text


def test_detect_aspects_in_question():
    assert detect_aspects("Is it waterproof and does it fit a 15 inch laptop?") == ["waterproof", "fit_size"] or \
        set(detect_aspects("Is it waterproof and does it fit a 15 inch laptop?")) == {"waterproof", "fit_size"}


@pytest.mark.parametrize("q,expected", [
    ("how is the battery", True),
    ("is the sound good", True),
    ("does the battery have a usb c port", False),       # detail question
    ("will it fit a 15 inch laptop", False),             # has a number -> detail
    ("how long does the battery take", False),
])
def test_opinion_vs_detail(q, expected):
    assert is_opinion_question(q) is expected


def test_question_words_map_to_topics():
    from reviewqa.aspects import question_topics, is_opinion_question, overview_intent
    assert question_topics("How long does it last?") == ["durability"]
    assert is_opinion_question("How long does it last?")
    assert question_topics("Does the water taste good?") == ["performance"]
    assert question_topics("Is it cheap?") == ["price_value"]
    assert question_topics("Is it costly?") == ["price_value"]
    # other "how long" questions are still detail questions
    assert not is_opinion_question("How long is the cable?")
    # the rule baseline tagger is not changed by the question-only words
    from reviewqa.aspects import detect_aspects
    assert detect_aspects("Is it cheap?") == []
    assert overview_intent("What do people complain about?") == "neg"
    assert overview_intent("What do people like?") == "pos"
    assert overview_intent("Is it durable?") == ""


def test_question_eval_runs_and_reports(tmp_path):
    import json
    from reviewqa.question_eval import evaluate_questions
    p = tmp_path / "q.jsonl"
    rows = [{"q": "Is it easy to install?", "topics": ["installation"], "kind": "opinion", "split": "dev"},
            {"q": "What do people complain about?", "topics": [], "kind": "overview_neg", "split": "dev"},
            {"q": "Does it come with a warranty?", "topics": [], "kind": "detail", "split": "dev"},
            {"q": "Is it bad?", "topics": [], "kind": "none", "split": "test"}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    r = evaluate_questions(str(p), "dev", show=False)
    assert r["n"] == 3 and r["correct"] == 1.0
