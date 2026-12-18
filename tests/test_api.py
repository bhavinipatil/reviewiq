import pytest

try:
    from fastapi.testclient import TestClient
except RuntimeError:       # test client package missing
    pytest.skip("install httpx2 (newer Starlette) or httpx (older Starlette) to run the API test",
                allow_module_level=True)

from reviewqa.api import create_app


def test_api_ask_metrics_and_cache(synth, agent):
    client = TestClient(create_app(agent))
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["products"] == len(synth.products)

    p = client.get("/products", params={"limit": 3}).json()
    assert len(p) == 3
    q = {"question": "How is the battery?", "asin": p[0]["asin"]}
    r1 = client.post("/ask", json=q).json()
    r2 = client.post("/ask", json=q).json()
    assert r2["cache_hit"] is True and r2["text"] == r1["text"]
    assert client.get("/metrics").json()["requests"] == 2
    assert client.post("/ask", json={"question": "  "}).status_code == 400
    assert client.post("/cache/invalidate").json()["removed"] >= 1


def test_prometheus_metrics_and_request_id(synth, agent):
    pytest.importorskip("prometheus_client")
    client = TestClient(create_app(agent))
    asin = synth.products[0].asin
    r = client.post("/ask", json={"question": "How is the price?", "asin": asin})
    assert r.headers.get("x-request-id")
    client.post("/ask", json={"question": "How is the price?", "asin": asin})
    client.post("/ask", json={"question": " "})
    text = client.get("/metrics/prometheus").text
    assert 'reviewqa_requests_total{cache_hit="false"' in text and 'cache_hit="true"' in text
    assert 'reviewqa_http_errors_total{status="400"} 1.0' in text
    assert "reviewqa_request_latency_seconds_bucket" in text
    assert "reviewqa_ungrounded_total 0.0" in text
    h = client.get("/health").json()
    assert h["cache_backend"] == "SemanticCache" and h["vector_store"] == "numpy"
