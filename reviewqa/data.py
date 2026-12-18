"""Load the Amazon Reviews 2023 files (McAuley Lab, UCSD) into our schema.

Reviews file lines have: rating, title, text, asin, parent_asin, user_id, timestamp (ms),
helpful_vote, verified_purchase. Meta file lines have: parent_asin, title, main_category, price.
We use parent_asin as the product id, because reviews of colour/size variants share it.
"""
from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from typing import Dict, Iterator, List, Optional, Tuple

from .schema import Product, Review


def iter_jsonl(path: str) -> Iterator[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # a truncated last line from an early-stopped download


def _price(v) -> Optional[float]:
    try:
        return float(str(v).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def load_amazon(review_path: str, meta_path: str, max_products: int = 2000, min_reviews: int = 20,
                max_reviews_per_product: int = 400, min_text_chars: int = 20) -> Tuple[List[Product], List[Review]]:
    by_asin: Dict[str, List[Review]] = defaultdict(list)
    for row in iter_jsonl(review_path):
        asin = row.get("parent_asin") or row.get("asin")
        text = (row.get("text") or "").strip()
        if not asin or len(text) < min_text_chars:
            continue
        lst = by_asin[asin]
        if len(lst) >= max_reviews_per_product:
            continue
        ts = int(row.get("timestamp") or 0)
        ts = ts // 1000 if ts > 10_000_000_000 else ts          # ms -> s
        lst.append(Review(id=f"{asin}-{len(lst)}", asin=asin, text=text, title=(row.get("title") or "").strip(),
                          rating=float(row.get("rating") or 0), helpful=int(row.get("helpful_vote") or 0),
                          verified=bool(row.get("verified_purchase")), ts=ts))
    keep = sorted((a for a, v in by_asin.items() if len(v) >= min_reviews), key=lambda a: -len(by_asin[a]))
    keep = set(keep[:max_products])

    products: Dict[str, Product] = {}
    for row in iter_jsonl(meta_path):
        asin = row.get("parent_asin")
        if asin in keep and asin not in products and row.get("title"):
            products[asin] = Product(asin, row["title"], row.get("main_category") or "", _price(row.get("price")))
    reviews = [r for a in keep if a in products for r in by_asin[a]]
    return list(products.values()), reviews


def default_paths(data_dir: str, category: str) -> Tuple[str, str]:
    return (os.path.join(data_dir, f"{category}_reviews.jsonl"), os.path.join(data_dir, f"{category}_meta.jsonl"))
