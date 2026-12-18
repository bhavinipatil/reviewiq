from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Product:
    asin: str          # we use Amazon's parent_asin as the product id
    title: str
    category: str = ""
    price: Optional[float] = None


@dataclass
class Review:
    id: str
    asin: str
    text: str
    title: str = ""
    rating: float = 0.0
    helpful: int = 0          # helpful votes
    verified: bool = False    # verified purchase
    ts: int = 0               # unix seconds
