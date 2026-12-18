import gzip
import shutil

from reviewqa.data import load_amazon
from reviewqa.synth import make_synthetic, write_amazon_jsonl


def test_loader_reads_amazon_2023_format(tmp_path):
    data = make_synthetic(6, (30, 40), seed=1)
    rp, mp = write_amazon_jsonl(data, str(tmp_path))
    products, reviews = load_amazon(rp, mp, max_products=100, min_reviews=10)
    long_enough = [r for r in data.reviews if len(r.text) >= 20]     # the loader skips tiny reviews
    assert len(products) == 6 and len(reviews) == len(long_enough)
    key = lambda r: (r.text, r.ts, r.helpful, r.verified)
    assert {key(r) for r in reviews} == {key(r) for r in long_enough}             # ms -> s handled


def test_loader_handles_gzip_and_truncated_last_line(tmp_path):
    data = make_synthetic(3, (30, 30), seed=2)
    rp, mp = write_amazon_jsonl(data, str(tmp_path))
    gz = rp + ".gz"
    with open(rp, "rb") as f, gzip.open(gz, "wb") as g:
        shutil.copyfileobj(f, g)
    with gzip.open(gz, "ab") as g:
        g.write(b'{"text": "cut off in the mid')                 # an early-stopped download
    products, reviews = load_amazon(gz, mp, min_reviews=5)
    assert len(products) == 3 and len(reviews) == len([r for r in data.reviews if len(r.text) >= 20])


def test_loader_drops_products_with_too_few_reviews(tmp_path):
    data = make_synthetic(4, (30, 30), seed=5)
    rp, mp = write_amazon_jsonl(data, str(tmp_path))
    products, _ = load_amazon(rp, mp, min_reviews=100)
    assert products == []
