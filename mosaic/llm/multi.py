"""Oracle client for several model families.

Wraps one shared cache and cost log and dispatches to provider-specific HTTP APIs, so that
the oracle-label gap can be measured across model families:

- openai: OpenAI chat/completions (gpt-5.4-nano/mini, gpt-5.5)
- openai_audio: OpenAI chat/completions for the audio models, which reject reasoning_effort
- anthropic: Anthropic messages API (claude-haiku/sonnet/opus 4.x)
- local: an OpenAI-compatible vLLM endpoint

Each provider is called with reasoning switched off (OpenAI reasoning_effort=none, no
thinking block for Anthropic), so that the oracle returns a <True>/<False> token without
spending the budget on hidden reasoning; the `reasoning` argument of `judge_raw` switches it
on. Text and images (base64) are supported, and audio parts for the OpenAI audio models;
content is normalized to OpenAI-style [{type: text|image_url}] parts and translated for each
provider.
"""

import asyncio
import os
import random

import aiohttp

from mosaic import config
from mosaic.llm.cache import ResponseCache, request_key
from mosaic.llm.ledger import CostLedger

MAX_RETRIES = 10

# Model -> (provider, endpoint base). Sizes are ordered from small to large within a family.
REGISTRY = {
    # OpenAI (reasoning_effort=none; the audio models take no such field).
    "gpt-5.4-nano": ("openai", "https://api.openai.com/v1"),
    "gpt-5.4-mini": ("openai", "https://api.openai.com/v1"),
    "gpt-5.5": ("openai", "https://api.openai.com/v1"),
    "gpt-audio-mini": ("openai_audio", "https://api.openai.com/v1"),
    "gpt-audio": ("openai_audio", "https://api.openai.com/v1"),
    # Anthropic (no thinking block).
    "claude-haiku-4-5": ("anthropic", "https://api.anthropic.com/v1"),
    "claude-sonnet-4-6": ("anthropic", "https://api.anthropic.com/v1"),
    "claude-opus-4-8": ("anthropic", "https://api.anthropic.com/v1"),
}

# USD per 1M tokens (input, output) for cost accounting (prices checked in 2026-06).
PRICES = {
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.5": (5.0, 30.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-opus-4-8": (5.0, 25.0),
}


# Reasoning-on control: Claude 4.6+ models take adaptive thinking with an effort level;
# older models (Haiku 4.5) take a thinking-token budget (min 1024).
BUDGET_THINKING_MODELS = {"claude-haiku-4-5"}
ANTHROPIC_THINKING = {"low": 1024, "medium": 2048, "high": 4096}


def register_local(model_name, base_url):
    """Register a self-hosted vLLM model (OpenAI-compatible), priced at zero.

    Args:
        model_name: Name under which the model is served and called.
        base_url: Endpoint base; requests go to `<base_url>/chat/completions`.
    """
    REGISTRY[model_name] = ("local", base_url.rstrip("/"))
    PRICES.setdefault(model_name, (0.0, 0.0))
    config.PRICES.setdefault(model_name, {"input": 0.0, "output": 0.0})


def parse_bool(text: str):
    """Parse a <True>/<False> reply.

    Returns:
        1 or 0, or None if the reply is empty or names both values or neither.
    """
    r = (text or "").strip().lower()
    t, f = "true" in r, "false" in r
    return 1 if (t and not f) else 0 if (f and not t) else None


class MultiOracle:
    """Oracle client that calls OpenAI, Anthropic and local models through one interface.

    All models share one response cache and one cost log.
    """

    def __init__(self, ledger=None, cache=None, concurrency=8):
        """Create the client; the HTTP session opens with the first request.

        Args:
            ledger: Cost log; a `CostLedger` on the default database when omitted.
            cache: Response cache; a `ResponseCache` on the default database when omitted.
            concurrency: Maximum number of requests in flight.
        """
        self.ledger = ledger or CostLedger()
        self.cache = cache or ResponseCache()
        self.sem = asyncio.Semaphore(concurrency)
        self._session = None

    async def _sess(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))
        return self._session

    async def close(self):
        """Close the HTTP session if one is open."""
        if self._session and not self._session.closed:
            await self._session.close()

    def _price(self, model, itok, otok, cached):
        if cached:
            return 0.0
        pin, pout = PRICES.get(model, (0.0, 0.0))
        return (itok * pin + otok * pout) / 1e6

    def _build(self, provider, base, model, system, user_parts, max_tokens, reasoning=None):
        """Build the provider-specific request and return (url, headers, payload)."""
        if provider in ("openai", "local", "openai_audio"):
            multimodal = any(p["type"] != "text" for p in user_parts)
            content = user_parts if multimodal else user_parts[0]["text"]
            payload = {
                "model": model,
                "max_completion_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
            }
            if provider == "openai":  # audio models reject reasoning_effort
                payload["reasoning_effort"] = reasoning or "none"
                if reasoning:  # room for hidden reasoning tokens
                    payload["max_completion_tokens"] = max(max_tokens, 8000)
            headers = {"Content-Type": "application/json"}
            if provider in ("openai", "openai_audio"):
                headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
            return f"{base}/chat/completions", headers, payload
        if provider == "anthropic":
            blocks = []
            for p in user_parts:
                if p["type"] == "text":
                    blocks.append({"type": "text", "text": p["text"]})
                else:  # image_url data URL -> Anthropic base64 source
                    url = p["image_url"]["url"]
                    b64 = url.split(",", 1)[1]
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64},
                        }
                    )
            payload = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": blocks}],
            }
            if reasoning:  # reasoning-on control
                if model in BUDGET_THINKING_MODELS:  # pre-4.6 models: token budget
                    budget = ANTHROPIC_THINKING[reasoning]
                    payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
                    payload["max_tokens"] = max(max_tokens, budget + 1024)
                else:  # Claude 4.6+: adaptive thinking + effort
                    payload["thinking"] = {"type": "adaptive"}
                    payload["output_config"] = {"effort": reasoning}
                    payload["max_tokens"] = max(max_tokens, 16000)
            headers = {
                "Content-Type": "application/json",
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
            }
            return f"{base}/messages", headers, payload
        raise ValueError(provider)

    def _parse(self, provider, data):
        if provider in ("openai", "local"):
            text = data["choices"][0]["message"]["content"] or ""
            u = data.get("usage", {})
            return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        if provider == "anthropic":
            parts = data.get("content", [])
            text = "".join(b.get("text", "") for b in parts if b.get("type") == "text")
            u = data.get("usage", {})
            return text, u.get("input_tokens", 0), u.get("output_tokens", 0)

    async def judge(
        self,
        model,
        system,
        user_parts,
        tag,
        max_tokens=2000,
        use_cache=True,
        reasoning=None,
        cache_ns=None,
    ):
        """Return the parsed verdict (1, 0 or None) of a True/False oracle prompt under `model`.

        The arguments are those of `judge_raw`.
        """
        return parse_bool(
            await self.judge_raw(
                model, system, user_parts, tag, max_tokens, use_cache, reasoning, cache_ns
            )
        )

    async def judge_raw(
        self,
        model,
        system,
        user_parts,
        tag,
        max_tokens=2000,
        use_cache=True,
        reasoning=None,
        cache_ns=None,
    ):
        """Return the raw oracle text (for multi-way and integer-parsed tasks).

        Args:
            model: Model name, a key of `REGISTRY`.
            system: System prompt.
            user_parts: User content as OpenAI-style parts.
            tag: Label under which the call is recorded in the cost log.
            max_tokens: Output-token limit; it is part of the cache key.
            use_cache: Whether to return a cached reply when there is one.
            reasoning: Effort level that turns on provider reasoning (OpenAI
                reasoning_effort, Anthropic extended thinking).
            cache_ns: Namespace for a fresh re-query. `reasoning` and `cache_ns` extend the
                cache key only when set, so the default key is the one of the released
                response cache (June 2026).

        Returns:
            The reply text, or None when the provider refuses the content or rejects a
            malformed audio payload; that outcome is cached as an empty reply.

        Raises:
            BudgetExceeded: If the logged spend has reached the cap when a request is due.
            RuntimeError: If the request is rejected for another reason or still fails after
                `MAX_RETRIES` attempts.
        """
        provider, base = REGISTRY[model]
        cache_payload = {"system": system, "user": user_parts, "mt": max_tokens}
        if reasoning:
            cache_payload["reasoning"] = reasoning
        if cache_ns:
            cache_payload["ns"] = cache_ns
        key = request_key(model, cache_payload)
        # Local and open models register a price of zero; everything else must be priced.
        led_model = model if model in config.PRICES else "gpt-5.4-nano"
        if provider == "local" and model not in config.PRICES:
            config.PRICES[model] = {"input": 0.0, "output": 0.0}
            led_model = model
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                self.ledger.record(
                    led_model, tag, hit["input_tokens"], hit["output_tokens"], cached=True
                )
                return hit["response"]
        self.ledger.check()
        url, headers, payload = self._build(
            provider, base, model, system, user_parts, max_tokens, reasoning
        )
        session = await self._sess()
        for attempt in range(MAX_RETRIES):
            async with self.sem:
                try:
                    async with session.post(url, json=payload, headers=headers) as r:
                        if r.status == 200:
                            data = await r.json()
                            break
                        body = await r.text()
                        retryable = r.status >= 500 or r.status in (408, 409, 429)
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    body, retryable = str(e), True
            if not retryable:
                # Fail soft: filtered content or a malformed media payload must not kill a
                # whole sweep, so it is treated as an unparseable (None) label.
                if (
                    '"content_filter"' in body
                    or "content_policy" in body
                    or ('"invalid_value"' in body and "input_audio" in body)
                ):
                    self.cache.put(key, model, "", 0, 0)
                    return None
                raise RuntimeError(f"{provider} {model} failed: {body[:300]}")
            await asyncio.sleep(min(60, 2**attempt) + random.random() * 2)
        else:
            raise RuntimeError(f"{model} failed after {MAX_RETRIES} retries")
        text, itok, otok = self._parse("openai" if provider == "openai_audio" else provider, data)
        self.ledger.record(led_model, tag, itok, otok)  # local models priced at zero
        self.cache.put(key, model, text, itok, otok)
        return text
