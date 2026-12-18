import itertools

from reviewqa.compare import compare, two_prop_z


def test_comparison_winner_always_agrees_with_the_hidden_truth(synth, corpus):
    """On synthetic data we know each product's true praise/complaint counts. Whenever the comparison
    names a winner, the truth must point the same way; it must never name a winner when a side is uncovered."""
    named = agree = 0
    for a, b in itertools.combinations([p.asin for p in synth.products[:8]], 2):
        _, cites, rows = compare(corpus, [a, b], ["price_value", "battery", "durability", "installation"])
        for r in rows:
            if r["result"] in (a, b):
                named += 1
                ta, tb = synth.truth[(a, r["topic"])], synth.truth[(b, r["topic"])]
                sa = ta["pos"] / max(1, ta["pos"] + ta["neg"])
                sb = tb["pos"] / max(1, tb["pos"] + tb["neg"])
                agree += (sa > sb) == (r["result"] == a)
            if r["result"] == "not_comparable":
                assert any(v["verdict"] == "not_covered" or v["positive"] + v["negative"] == 0
                           for v in r["products"].values())
        for c in cites:
            assert corpus.verify_quote(c["review_id"], c["quote"])
    assert named >= 5 and agree == named


def test_z_test_is_symmetric_and_needs_a_real_gap():
    assert abs(two_prop_z(50, 100, 50, 100)) < 1e-9
    assert two_prop_z(80, 100, 40, 100) > 1.96 and two_prop_z(40, 100, 80, 100) < -1.96
    assert abs(two_prop_z(6, 10, 5, 10)) < 1.96          # small samples: no winner


def test_agent_compare_endpoint_text(synth, agent):
    a, b = synth.products[0].asin, synth.products[1].asin
    ans = agent.compare("Which one has the better price?", [a, b])
    assert ans.route == "compare" and ans.topics == ["price_value"] and ans.grounded
    assert "#1" in ans.text and "#2" in ans.text
    assert agent.compare("x", [a]).needs_clarification


def test_followup_carries_product_and_topic_and_is_traced(synth, agent):
    p = synth.products[0]
    first = agent.ask(f"How is the price on the {p.title}?", session_id="s1", use_cache=False)
    assert first.topics == ["price_value"]
    nxt = agent.ask("Any complaints?", session_id="s1", use_cache=False)
    assert nxt.asin == p.asin and nxt.topics == ["price_value"]
    assert any("product carried over" in t for t in nxt.trace)
    assert any("topics carried over" in t for t in nxt.trace)
    new_topic = agent.ask("And the battery?", session_id="s1", use_cache=False)
    assert new_topic.asin == p.asin and new_topic.topics == ["battery"]
    other = agent.ask("Why?", session_id="other", use_cache=False)     # no history -> asks which product
    assert other.needs_clarification


def test_api_compare_and_session(synth, agent):
    from fastapi.testclient import TestClient
    from reviewqa.api import create_app
    client = TestClient(create_app(agent))
    a, b = synth.products[0].asin, synth.products[1].asin
    r = client.post("/compare", json={"asins": [a, b], "question": "price"})
    assert r.status_code == 200 and r.json()["route"] == "compare"
    assert client.post("/compare", json={"asins": [a, a]}).status_code == 400
    assert client.post("/compare", json={"asins": [a, "NOPE"]}).status_code == 404
    client.post("/ask", json={"question": "How is the battery?", "asin": a, "session_id": "u1"})
    r2 = client.post("/ask", json={"question": "Why?", "session_id": "u1"}).json()
    assert r2["asin"] == a and r2["topics"] == ["battery"]
