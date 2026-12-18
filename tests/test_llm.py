import pytest

from reviewqa.answer import validate_llm_text
from reviewqa.llm import CircuitBreaker, FallbackChain, FlakyLLM, LLMError, SimLLM


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


PROMPT = "Product: x\nQuestion: q\n\nDRAFT:\nBattery: mostly positive. 8 reviewers praise it."


def test_breaker_opens_then_half_opens():
    clock = Clock()
    b = CircuitBreaker(limit=2, cooldown_s=30, clock=clock)
    b.record(False)
    assert b.allow()
    b.record(False)
    assert not b.allow()            # open
    clock.t = 31
    assert b.allow()                # half-open: one trial allowed
    b.record(True)
    assert b.allow() and b.fails == 0


def test_fallback_to_second_provider_and_breaker_skips_dead_one():
    primary = FlakyLLM("p", always_fail=True)
    backup = SimLLM("b", 1.0, 1.0)
    chain = FallbackChain([primary, backup], breaker_limit=2)
    r1 = chain.generate(PROMPT)
    assert r1.fallback_used and r1.model == "b"
    chain.generate(PROMPT)
    calls_when_open = primary.calls
    chain.generate(PROMPT)
    assert primary.calls == calls_when_open     # breaker is open: primary is no longer called


def test_all_providers_failing_raises():
    chain = FallbackChain([FlakyLLM(always_fail=True), FlakyLLM(always_fail=True)])
    with pytest.raises(LLMError):
        chain.generate(PROMPT)


def test_validator_rejects_invented_numbers_and_citations():
    draft = 'Battery: mostly positive. 8 reviewers praise it and 2 complain. "Great." [1]'
    assert validate_llm_text("8 praise it and 2 complain [1].", draft, n_cites=1)
    assert not validate_llm_text("9999 reviewers love it [1].", draft, n_cites=1)   # invented number
    assert not validate_llm_text("8 praise it [7].", draft, n_cites=1)               # citation that does not exist
    assert not validate_llm_text("", draft, n_cites=1)
