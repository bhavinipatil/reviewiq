"""Tests the download script against a LOCAL fake server that serves gzip files in the Amazon layout."""
import functools
import gzip
import http.server
import json
import threading

import pytest

from reviewqa import download
from reviewqa.synth import make_synthetic, write_amazon_jsonl


@pytest.fixture()
def server(tmp_path, monkeypatch):
    data = make_synthetic(5, (40, 40), seed=11)
    rp, mp = write_amazon_jsonl(data, str(tmp_path / "plain"))
    root = tmp_path / "srv"
    (root / "review_categories").mkdir(parents=True)
    (root / "meta_categories").mkdir(parents=True)
    for src, dst in ((rp, root / "review_categories" / "Test.jsonl.gz"), (mp, root / "meta_categories" / "meta_Test.jsonl.gz")):
        with open(src, "rb") as f, gzip.open(dst, "wb") as g:
            g.write(f.read())
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(download, "BASE", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield data
    httpd.shutdown()


def test_download_streams_only_what_it_needs(server, tmp_path):
    out = tmp_path / "out"
    rp, mp = download.download_category("Test", str(out), max_reviews=120, max_products=3, min_reviews=10)
    lines = open(rp, encoding="utf-8").read().splitlines()
    assert len(lines) == 120                                    # stopped early, did not read everything
    metas = [json.loads(l) for l in open(mp, encoding="utf-8")]
    assert 1 <= len(metas) <= 3
    assert all("parent_asin" in m and "title" in m for m in metas)


def test_hf_source_streams_plain_jsonl(tmp_path, monkeypatch):
    data = make_synthetic(5, (40, 40), seed=11)
    rp, mp = write_amazon_jsonl(data, str(tmp_path / "plain"))
    root = tmp_path / "srv" / "raw"
    (root / "review_categories").mkdir(parents=True)
    (root / "meta_categories").mkdir(parents=True)
    import shutil
    shutil.copy(rp, root / "review_categories" / "Test.jsonl")
    shutil.copy(mp, root / "meta_categories" / "meta_Test.jsonl")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / "srv"))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(download, "HF_BASE", f"http://127.0.0.1:{httpd.server_port}/raw")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    try:
        out = tmp_path / "out"
        r, m = download.download_category("Test", str(out), max_reviews=100, max_products=3, min_reviews=10, source="hf")
        assert len(open(r, encoding="utf-8").read().splitlines()) == 100
        assert all("parent_asin" in json.loads(l) for l in open(m, encoding="utf-8"))
    finally:
        httpd.shutdown()


def test_http_errors_become_a_helpful_message(tmp_path, monkeypatch):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))   # empty: every file is 404
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(download, "BASE", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    try:
        with pytest.raises(download.DownloadError) as e:
            download.download_category("Nope", str(tmp_path / "o"), max_reviews=10)
        assert "404" in str(e.value) and "--source hf" in str(e.value)
    finally:
        httpd.shutdown()
