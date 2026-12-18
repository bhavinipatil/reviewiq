"""Conversation memory for follow-up questions.

Only two things are carried between turns, both visible in the trace:
  * the product, when a question doesn't name one ("is it durable?" after asking about product X);
  * the topics, when a question is a short follow-up with no topic of its own ("why?", "any complaints?",
    "tell me more" after "is it easy to install?").
Sessions expire after `ttl_s`. RedisSessionStore shares them between API workers.
"""
from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from typing import List, Optional, Tuple

_FOLLOW = re.compile(r"^\s*(and|also|so|but|why|how come|really|tell me more|more|what else|anything else|"
                     r"any (other )?(complaints?|problems?|issues?|praise)|is that (true|right)|explain)\b", re.I)


def is_followup(question: str) -> bool:
    words = re.findall(r"[a-z']+", question.lower())
    return bool(_FOLLOW.search(question)) or len(words) <= 2


def resolve_followup(question: str, state: Optional[dict], asin: Optional[str],
                     topics: List[str]) -> Tuple[Optional[str], List[str], List[str]]:
    """Returns (asin, topics, notes for the trace). `asin` is the product the question itself names (or None)."""
    notes: List[str] = []
    if not state:
        return asin, topics, notes
    if asin is None and state.get("asin"):
        asin = state["asin"]
        notes.append("follow-up: product carried over from the previous question")
    if not topics and state.get("topics") and asin == state.get("asin") and is_followup(question):
        topics = list(state["topics"])
        notes.append("follow-up: topics carried over from the previous question: " + ", ".join(topics))
    return asin, topics, notes


class SessionStore:
    def __init__(self, ttl_s: float = 1800, max_sessions: int = 10000, clock=time.time):
        self.ttl_s, self.max_sessions, self.clock = ttl_s, max_sessions, clock
        self._d: "OrderedDict[str, dict]" = OrderedDict()

    def get(self, sid: str) -> Optional[dict]:
        st = self._d.get(sid)
        if st is None or self.clock() - st["ts"] > self.ttl_s:
            self._d.pop(sid, None)
            return None
        return st

    def set(self, sid: str, asin: Optional[str], topics: List[str]) -> None:
        self._d[sid] = {"asin": asin, "topics": list(topics), "ts": self.clock()}
        self._d.move_to_end(sid)
        while len(self._d) > self.max_sessions:
            self._d.popitem(last=False)


class RedisSessionStore:
    def __init__(self, client, ttl_s: float = 1800, prefix: str = "rqa:sess"):
        self.r, self.ttl_s, self.prefix = client, ttl_s, prefix

    def get(self, sid: str) -> Optional[dict]:
        try:
            raw = self.r.get(f"{self.prefix}:{sid}")
            return json.loads(raw) if raw else None
        except Exception:
            return None

    def set(self, sid: str, asin: Optional[str], topics: List[str]) -> None:
        try:
            self.r.set(f"{self.prefix}:{sid}", json.dumps({"asin": asin, "topics": list(topics)}), ex=int(self.ttl_s))
        except Exception:
            pass
