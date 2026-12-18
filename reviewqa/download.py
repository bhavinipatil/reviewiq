"""Stream the Amazon Reviews 2023 data (McAuley Lab, UCSD) WITHOUT downloading whole category files.

Category files are huge (Electronics reviews alone are tens of GB uncompressed). We stream the
gzip file, keep only the first N review lines, pick the products that have enough reviews, then
scan the (smaller) metadata file once and keep only those products.
"""
from __future__ import annotations

import gzip
import json
import os
import urllib.error
import urllib.request
from collections import Counter
from typing import Iterable, Set

BASE = "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw"          # source "ucsd" (gzip files)
HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"   # source "hf" (plain jsonl)


class DownloadError(RuntimeError):
    pass


def review_url(category: str, source: str = "ucsd") -> str:
    if source == "hf":
        return f"{HF_BASE}/review_categories/{category}.jsonl"
    return f"{BASE}/review_categories/{category}.jsonl.gz"


def meta_url(category: str, source: str = "ucsd") -> str:
    if source == "hf":
        return f"{HF_BASE}/meta_categories/meta_{category}.jsonl"
    return f"{BASE}/meta_categories/meta_{category}.jsonl.gz"


def _stream_lines(url: str) -> Iterable[bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; reviewiq/0.1)"})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        raise DownloadError(f"HTTP {e.code} {e.reason} for {url}\n"
                            f"Check the category name (for example Appliances, Electronics). If the server blocks this "
                            f"host, try the other source: add --source hf (or --source ucsd).") from None
    except urllib.error.URLError as e:
        raise DownloadError(f"cannot reach {url}: {e.reason}\n"
                            f"This machine may not be allowed to reach that host. Try --source hf (or --source ucsd), "
                            f"or download on another machine and copy the files.") from None
    try:
        if url.endswith(".gz"):
            yield from gzip.GzipFile(fileobj=resp)
        else:
            yield from resp                      # plain jsonl: one line at a time, we stop early
    except (EOFError, OSError):
        return                       # truncated stream: keep what we have
    finally:
        resp.close()


def download_reviews(category: str, out_path: str, max_reviews: int, source: str = "ucsd") -> int:
    n = 0
    with open(out_path, "wb") as f:
        for line in _stream_lines(review_url(category, source)):
            f.write(line if line.endswith(b"\n") else line + b"\n")
            n += 1
            if n % 50000 == 0:
                print(f"  reviews: {n}", flush=True)
            if n >= max_reviews:
                break
    return n


def choose_products(reviews_path: str, max_products: int, min_reviews: int) -> Set[str]:
    cnt: Counter = Counter()
    with open(reviews_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = row.get("parent_asin") or row.get("asin")
            if asin:
                cnt[asin] += 1
    return {a for a, c in cnt.most_common(max_products) if c >= min_reviews}


def download_meta(category: str, out_path: str, wanted: Set[str], scan_limit: int = 0, source: str = "ucsd") -> int:
    found, scanned = set(), 0
    with open(out_path, "wb") as f:
        for line in _stream_lines(meta_url(category, source)):
            scanned += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = row.get("parent_asin")
            if asin in wanted and asin not in found:
                f.write(line if line.endswith(b"\n") else line + b"\n")
                found.add(asin)
            if scanned % 100000 == 0:
                print(f"  meta lines scanned: {scanned}, products found: {len(found)}/{len(wanted)}", flush=True)
            if len(found) == len(wanted) or (scan_limit and scanned >= scan_limit):
                break
    return len(found)


def download_category(category: str, out_dir: str, max_reviews: int = 300_000, max_products: int = 2000,
                      min_reviews: int = 20, meta_scan_limit: int = 0, source: str = "ucsd"):
    os.makedirs(out_dir, exist_ok=True)
    rp = os.path.join(out_dir, f"{category}_reviews.jsonl")
    mp = os.path.join(out_dir, f"{category}_meta.jsonl")
    print(f"Streaming up to {max_reviews} reviews of {category} from source '{source}' ...")
    n = download_reviews(category, rp, max_reviews, source)
    print(f"Got {n} review lines. Choosing products with >= {min_reviews} reviews ...")
    wanted = choose_products(rp, max_products, min_reviews)
    print(f"{len(wanted)} products chosen. Scanning the metadata file for them ...")
    got = download_meta(category, mp, wanted, meta_scan_limit, source)
    print(f"Metadata found for {got}/{len(wanted)} products.")
    return rp, mp
