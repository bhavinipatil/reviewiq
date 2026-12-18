"""LLM layer: providers, circuit breaker, fallback chain, and two model tiers (small / large).

Everything works with NO API key: tiers fall back to `SimLLM`, which returns the grounded draft
unchanged and reports estimated token counts, so routing/caching/cost logic can be tested offline.
Simulated costs are for testing the mechanism only; real numbers need real API runs.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    in_tokens: int
    out_tokens: int
    cost: float
    model: str
    provider: str
    latency_ms: float
    fallback_used: bool = False


def est_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


class BaseLLM:
    provider = "base"

    def __init__(self, model: str, in_per_mtok: float, out_per_mtok: float):
        self.model, self.pin, self.pout = model, in_per_mtok, out_per_mtok

    def price(self, in_tokens: int, out_tokens: int) -> float:
        return (in_tokens * self.pin + out_tokens * self.pout) / 1e6

    def generate(self, prompt: str, system: str = "", max_tokens: int = 300) -> LLMResult:
        raise NotImplementedError


class SimLLM(BaseLLM):
    """Offline stand-in: returns the DRAFT section of the prompt unchanged."""
    provider = "sim"

    def generate(self, prompt: str, system: str = "", max_tokens: int = 300) -> LLMResult:
        t0 = time.perf_counter()
        m = re.search(r"DRAFT:\n(.*)\Z", prompt, re.S)
        text = (m.group(1) if m else prompt).strip()
        in_t, out_t = est_tokens(system + prompt), min(est_tokens(text), max_tokens)
        return LLMResult(text, in_t, out_t, self.price(in_t, out_t), self.model, self.provider,
                         (time.perf_counter() - t0) * 1000)


class FlakyLLM(SimLLM):
    """Test double: fails `fail_times` calls (or forever), optionally returns a custom text."""
    provider = "flaky"

    def __init__(self, model="flaky", in_per_mtok=1.0, out_per_mtok=1.0, fail_times: int = 0,
                 always_fail: bool = False, text: Optional[str] = None):
        super().__init__(model, in_per_mtok, out_per_mtok)
        self.fail_times, self.always_fail, self.text, self.calls = fail_times, always_fail, text, 0

    def generate(self, prompt, system="", max_tokens=300):
        self.calls += 1
        if self.always_fail or self.calls <= self.fail_times:
            raise LLMError("simulated provider outage")
        res = super().generate(prompt, system, max_tokens)
        if self.text is not None:
            res.text = self.text
        return res


class AnthropicLLM(BaseLLM):
    provider = "anthropic"

    def __init__(self, model, in_per_mtok, out_per_mtok, api_key: Optional[str] = None):
        super().__init__(model, in_per_mtok, out_per_mtok)
        import anthropic
        self._c = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, prompt, system="", max_tokens=300):
        t0 = time.perf_counter()
        try:
            r = self._c.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                        messages=[{"role": "user", "content": prompt}])
        except Exception as e:  # network, rate limit, 5xx ...
            raise LLMError(f"anthropic: {e}") from e
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        i, o = r.usage.input_tokens, r.usage.output_tokens
        return LLMResult(text, i, o, self.price(i, o), self.model, self.provider, (time.perf_counter() - t0) * 1000)


class OpenAILLM(BaseLLM):
    provider = "openai"

    def __init__(self, model, in_per_mtok, out_per_mtok, api_key: Optional[str] = None):
        super().__init__(model, in_per_mtok, out_per_mtok)
        from openai import OpenAI
        self._c = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def generate(self, prompt, system="", max_tokens=300):
        t0 = time.perf_counter()
        try:
            r = self._c.chat.completions.create(
                model=self.model, max_completion_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        except Exception as e:
            raise LLMError(f"openai: {e}") from e
        i, o = r.usage.prompt_tokens, r.usage.completion_tokens
        return LLMResult(r.choices[0].message.content or "", i, o, self.price(i, o), self.model, self.provider,
                         (time.perf_counter() - t0) * 1000)


class OpenAICompatLLM(BaseLLM):
    """Any OpenAI-compatible chat API: Groq (free tier), a local Ollama / vLLM server, etc. Uses only the
    standard library, so no extra package is needed. Prices default to 0 because free tiers have no
    per-token price; set them in config/pricing.json if you use a paid endpoint."""
    provider = "openai_compat"

    def __init__(self, model, in_per_mtok, out_per_mtok, base_url: str, api_key: Optional[str] = None,
                 label: str = "openai_compat", timeout: float = 60.0):
        super().__init__(model, in_per_mtok, out_per_mtok)
        self.base_url, self.api_key, self.timeout = base_url.rstrip("/"), api_key, timeout
        self.provider = label

    def generate(self, prompt, system="", max_tokens=300):
        import urllib.error
        import urllib.request
        t0 = time.perf_counter()
        body = json.dumps({"model": self.model, "max_tokens": max_tokens, "temperature": 0.2,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": prompt}]}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "reviewiq/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
        except Exception as e:     # HTTP 429/5xx, timeout, DNS ...
            raise LLMError(f"{self.provider}: {e}") from e
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"{self.provider}: unexpected reply") from e
        u = data.get("usage") or {}
        i, o = u.get("prompt_tokens", est_tokens(system + prompt)), u.get("completion_tokens", est_tokens(text))
        return LLMResult(text, i, o, self.price(i, o), self.model, self.provider, (time.perf_counter() - t0) * 1000)


def compat_from_env() -> List[BaseLLM]:
    """OpenAI-compatible providers configured by environment variables (tried before the paid ones):
       GROQ_API_KEY=...                    Groq's free tier (model: REVIEWQA_GROQ_MODEL)
       REVIEWQA_LLM_BASE_URL=http://...    any other server, e.g. http://localhost:11434/v1 for Ollama
                                           (model: REVIEWQA_LLM_MODEL, key: REVIEWQA_LLM_API_KEY)"""
    out: List[BaseLLM] = []
    if os.environ.get("GROQ_API_KEY"):
        out.append(OpenAICompatLLM(os.environ.get("REVIEWQA_GROQ_MODEL", "llama-3.3-70b-versatile"), 0.0, 0.0,
                                   "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], label="groq"))
    if os.environ.get("REVIEWQA_LLM_BASE_URL") and os.environ.get("REVIEWQA_LLM_MODEL"):
        out.append(OpenAICompatLLM(os.environ["REVIEWQA_LLM_MODEL"], 0.0, 0.0, os.environ["REVIEWQA_LLM_BASE_URL"],
                                   os.environ.get("REVIEWQA_LLM_API_KEY"), label="custom"))
    return out


class CircuitBreaker:
    """Stop calling a provider after `limit` consecutive failures; try again after `cooldown_s`."""

    def __init__(self, limit: int = 2, cooldown_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.cooldown_s, self.clock = limit, cooldown_s, clock
        self.fails, self.opened_at = 0, None

    def allow(self) -> bool:
        if self.fails < self.limit:
            return True
        if self.clock() - (self.opened_at or 0) >= self.cooldown_s:   # half-open: let one try through
            return True
        return False

    def record(self, ok: bool) -> None:
        if ok:
            self.fails, self.opened_at = 0, None
        else:
            self.fails += 1
            if self.fails >= self.limit:
                self.opened_at = self.clock()


class FallbackChain:
    def __init__(self, providers: List[BaseLLM], breaker_limit: int = 2, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.providers = providers
        self.breakers = [CircuitBreaker(breaker_limit, cooldown_s, clock) for _ in providers]

    def estimate(self, in_tokens: int, out_tokens: int) -> float:
        return self.providers[0].price(in_tokens, out_tokens)

    def generate(self, prompt: str, system: str = "", max_tokens: int = 300) -> LLMResult:
        errors = []
        for idx, (p, br) in enumerate(zip(self.providers, self.breakers)):
            if not br.allow():
                errors.append(f"{p.provider}: circuit open")
                continue
            try:
                res = p.generate(prompt, system, max_tokens)
                br.record(True)
                res.fallback_used = idx > 0
                return res
            except LLMError as e:
                br.record(False)
                errors.append(str(e))
        raise LLMError("all providers failed: " + "; ".join(errors))


def load_pricing(path: Optional[str] = None) -> dict:
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "pricing.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_tiers(pricing_path: Optional[str] = None, offline: Optional[bool] = None) -> Dict[str, FallbackChain]:
    """tier name -> FallbackChain. Uses real providers whose API key is set; otherwise SimLLM."""
    pr = load_pricing(pricing_path)
    if offline is None:
        offline = os.environ.get("REVIEWQA_OFFLINE", "") == "1"
    tiers: Dict[str, FallbackChain] = {}
    for tier, entries in pr["tiers"].items():
        provs: List[BaseLLM] = []
        if not offline:
            provs += compat_from_env()
            for e in entries:
                try:
                    if e["provider"] == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
                        provs.append(AnthropicLLM(e["model"], e["in_per_mtok"], e["out_per_mtok"]))
                    elif e["provider"] == "openai" and os.environ.get("OPENAI_API_KEY"):
                        provs.append(OpenAILLM(e["model"], e["in_per_mtok"], e["out_per_mtok"]))
                except ImportError:
                    pass  # SDK not installed: skip that provider
        if not provs:
            s = pr["sim"][tier]
            provs = [SimLLM(s["model"], s["in_per_mtok"], s["out_per_mtok"])]
        tiers[tier] = FallbackChain(provs)
    return tiers
