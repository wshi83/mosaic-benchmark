"""Unit tests of the cost ledger, the response cache and the reply parser (no network)."""

import pytest

from mosaic import config
from mosaic.llm.cache import ResponseCache, request_key
from mosaic.llm.client import parse_bool
from mosaic.llm.ledger import BudgetExceeded, CostLedger


def test_ledger_records_and_caps(tmp_path):
    led = CostLedger(db_path=tmp_path / "l.sqlite", cap_usd=0.01)
    cost = led.record(config.CHAT_MODEL, "test", input_tokens=1000, output_tokens=100)
    assert cost == pytest.approx((1000 * 5.0 + 100 * 30.0) / 1e6)
    led.check()  # 0.008 < 0.01, under the cap
    led.record(config.CHAT_MODEL, "test", input_tokens=1000, output_tokens=100)
    with pytest.raises(BudgetExceeded):
        led.check()
    assert led.spent() == pytest.approx(2 * cost)
    assert led.spent_by_tag()["test"]["calls"] == 2


def test_cached_calls_are_free(tmp_path):
    led = CostLedger(db_path=tmp_path / "l.sqlite", cap_usd=1.0)
    assert led.record(config.CHAT_MODEL, "t", 10_000, 10_000, cached=True) == 0.0
    assert led.spent() == 0.0


def test_cache_roundtrip(tmp_path):
    cache = ResponseCache(db_path=tmp_path / "c.sqlite")
    key = request_key("m", {"messages": [{"role": "user", "content": "hi"}]})
    assert cache.get(key) is None
    cache.put(key, "m", "<True>", 12, 3)
    hit = cache.get(key)
    assert hit == {"response": "<True>", "input_tokens": 12, "output_tokens": 3}
    # The key does not depend on the order of the dict keys.
    assert key == request_key("m", {"messages": [{"content": "hi", "role": "user"}]})


def test_parse_bool():
    assert parse_bool("<True>") == 1
    assert parse_bool(" false.") == 0
    assert parse_bool("True or False") is None
    assert parse_bool("") is None
