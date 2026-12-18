"""Cost-aware router: easy questions go to the small model, hard ones to the large model.

Rule-based on purpose (free, instant, explainable). A weak small-model answer is escalated by the
agent (see agent.py), so a wrong routing guess costs money, not correctness.
"""
from __future__ import annotations

from typing import List

HARD_WORDS = ("compare", "versus", " vs ", "better than", "difference", "why", "explain", "pros and cons",
              "should i", "which one", "recommend", "trade-off", "tradeoff")


class Router:
    def __init__(self, hard_threshold: int = 2):
        self.hard_threshold = hard_threshold

    def score(self, question: str, aspects: List[str]) -> int:
        q = " " + question.lower() + " "
        s = 0
        s += 2 if len(aspects) >= 3 else 1 if len(aspects) == 2 else 0
        s += 2 if any(w in q for w in HARD_WORDS) else 0
        s += 1 if len(question.split()) > 25 else 0
        return s

    def decide(self, question: str, aspects: List[str]) -> str:
        return "large" if self.score(question, aspects) >= self.hard_threshold else "small"
