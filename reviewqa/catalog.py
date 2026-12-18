"""Fine-grained product types ("Refrigerator Parts & Accessories", "Coffee Machine Accessories") from the
Amazon metadata file, used so a comparison is between products of the same kind. Loaded at runtime, so the
index does not need rebuilding."""
from __future__ import annotations

import json
import os
from typing import Dict, Optional


def load_product_types(meta_path: Optional[str]) -> Dict[str, str]:
    """parent_asin -> most specific category name. Empty dict if the file is missing."""
    if not meta_path or not os.path.exists(meta_path):
        return {}
    out: Dict[str, str] = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cats = row.get("categories") or []
            if row.get("parent_asin") and cats:
                out[row["parent_asin"]] = cats[-1]
    return out


def same_type_warning(types: Dict[str, str], a: str, b: str) -> Optional[str]:
    ta, tb = types.get(a), types.get(b)
    if ta and tb and ta != tb:
        return f"These are different kinds of products ({ta} vs {tb}), so the comparison may not be meaningful."
    return None
