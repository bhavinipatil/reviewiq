from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    # --- opinion aggregation ---
    min_mentions: int = 3            # fewer mentions than this -> "not covered" (we abstain)
    positive_share: float = 0.65     # weighted share of praise >= this -> "positive"
    negative_share: float = 0.35     # weighted share of praise <= this -> "negative"
    half_life_years: float = 2.0     # a review this old counts half as much as the newest one
    trend_gap: float = 0.25          # change in complaint share (old third vs new third) to report a trend
    trend_z: float = 1.96            # ...and it must also be statistically significant (two-proportion z-test)
    max_quote_chars: int = 300
    quotes_per_side: int = 2
    evidence_pool: int = 30          # quotes kept per side (shown in 'more reviews'; re-ranked for the answer)
    quote_rerank: bool = True        # order quotes by relevance to the question, not only by helpful votes
    # --- retrieval ---
    k_retrieve: int = 5
    rrf_k: int = 60
    pool: int = 50
    # --- cache ---
    cache_threshold: float = 0.90
    cache_ttl_s: int = 3600
    cache_max_entries: int = 20000
    # --- llm ---
    max_tokens: int = 300
