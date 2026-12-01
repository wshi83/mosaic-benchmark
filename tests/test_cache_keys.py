"""Tests of cache-key stability for MultiOracle.judge_raw (no network).

The released response cache (results/llm_cache.sqlite) is keyed by the June 2026 payload
{system, user, mt}. The opt-in `reasoning` and `cache_ns` arguments must leave that key
unchanged when unset, or a run from the cache would miss every cached verdict.
"""

import asyncio
import hashlib
import json

import pytest

from mosaic.llm import multi
from mosaic.llm.cache import request_key

MODEL = "gpt-5.4-nano"
SYSTEM = (
    "Read the following online comment, and only reply <True> if it is toxic, or <False> otherwise."
)
USER = [{"type": "text", "text": "an example comment"}]
MT = 2000


class FakeCache:
    """Cache that records every lookup and always hits, so judge_raw never reaches the network."""

    def __init__(self):
        self.keys = []

    def get(self, key):
        self.keys.append(key)
        return {"response": "<True>", "input_tokens": 1, "output_tokens": 1}

    def put(self, *a, **k):
        raise AssertionError("cache.put means a request was sent")


class FakeLedger:
    def record(self, *a, **k):
        return 0.0

    def check(self):
        raise AssertionError("ledger.check means a request was about to be sent")


@pytest.fixture
def oracle(monkeypatch):
    async def no_network(self):
        raise AssertionError("network session requested")

    monkeypatch.setattr(multi.MultiOracle, "_sess", no_network)
    return multi.MultiOracle(ledger=FakeLedger(), cache=FakeCache())


def key_of(oracle, **kw):
    out = asyncio.run(oracle.judge_raw(MODEL, SYSTEM, USER, "test", max_tokens=MT, **kw))
    assert out == "<True>"
    return oracle.cache.keys[-1]


def june_key():
    """Return the key as the June 2026 code built it, recomputed without request_key."""
    blob = json.dumps(
        {"system": SYSTEM, "user": USER, "mt": MT}, sort_keys=True, ensure_ascii=False
    )
    return MODEL + ":" + hashlib.sha256(blob.encode()).hexdigest()


def test_default_key_unchanged(oracle):
    k = key_of(oracle)
    assert k == request_key(MODEL, {"system": SYSTEM, "user": USER, "mt": MT})
    assert k == june_key()
    assert key_of(oracle, reasoning=None, cache_ns=None) == k
    assert key_of(oracle, reasoning="", cache_ns="") == k  # falsy values are "unset"


@pytest.mark.parametrize(
    "kw", [{"reasoning": "low"}, {"cache_ns": "rerun1"}, {"reasoning": "low", "cache_ns": "rerun1"}]
)
def test_opt_in_settings_change_key(oracle, kw):
    k = key_of(oracle, **kw)
    assert k != june_key()
    payload = {"system": SYSTEM, "user": USER, "mt": MT}
    if kw.get("reasoning"):
        payload["reasoning"] = kw["reasoning"]
    if kw.get("cache_ns"):
        payload["ns"] = kw["cache_ns"]
    assert k == request_key(MODEL, payload)


def test_reasoning_and_namespace_keys_distinct(oracle):
    keys = {
        key_of(oracle, **kw)
        for kw in (
            {},
            {"reasoning": "low"},
            {"reasoning": "high"},
            {"cache_ns": "a"},
            {"cache_ns": "b"},
            {"reasoning": "low", "cache_ns": "a"},
        )
    }
    assert len(keys) == 6
