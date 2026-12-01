"""Async client for the Azure OpenAI and OpenAI chat and embedding endpoints.

The client carries the response cache and the cost log. Chat calls go through `chat()` and
embedding calls through `embed()`. `chat()` sends reasoning_effort="none" unless told
otherwise: the oracle only answers <True> or <False>, and hidden reasoning would multiply
the output cost of every judgment.
"""

import asyncio
import random

import aiohttp

from mosaic import config
from mosaic.llm.cache import ResponseCache, request_key
from mosaic.llm.ledger import CostLedger

MAX_RETRIES = 12
CONCURRENCY = 16


class ContentFiltered(RuntimeError):
    """The content filter refused the row.

    The row counts as an unparseable oracle reply, not as a failure of the run.
    """


class OpenAIClient:
    """Chat and embeddings client for the OpenAI API, through Azure OpenAI or OpenAI itself.

    `provider` selects the endpoint: 'azure' (the default) or 'openai'. The UQE validation
    ran on Azure; the MOSAIC runs and all text embeddings used the OpenAI endpoint.
    """

    def __init__(
        self,
        ledger: CostLedger = None,
        cache: ResponseCache = None,
        concurrency: int = CONCURRENCY,
        provider: str = "azure",
    ):
        """Create the client; the HTTP session opens with the first request.

        Args:
            ledger: Cost log; a `CostLedger` on the default database when omitted.
            cache: Response cache; a `ResponseCache` on the default database when omitted.
            concurrency: Maximum number of requests in flight.
            provider: 'azure' or 'openai'.
        """
        self.ledger = ledger or CostLedger()
        self.cache = cache or ResponseCache()
        self.sem = asyncio.Semaphore(concurrency)
        self.provider = provider
        self._session = None

    async def _ensure_session(self):
        if self._session is None or self._session.closed:
            if self.provider == "openai":
                import os

                headers = {
                    "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                    "Content-Type": "application/json",
                }
            else:
                if not config.AZURE_API_KEY or not config.AZURE_ENDPOINT:
                    raise RuntimeError(
                        "AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY are not set (no .env). "
                        "Only the scripts that call a model need credentials; see "
                        "docs/reproducing.md."
                    )
                headers = {"api-key": config.AZURE_API_KEY, "Content-Type": "application/json"}
            self._session = aiohttp.ClientSession(
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=600),
            )
        return self._session

    async def close(self):
        """Close the HTTP session if one is open."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def _post(self, path: str, payload: dict) -> dict:
        session = await self._ensure_session()
        base = "https://api.openai.com/v1" if self.provider == "openai" else config.AZURE_ENDPOINT
        url = f"{base}/{path}"
        for attempt in range(MAX_RETRIES):
            retry_after = None
            async with self.sem:
                try:
                    async with session.post(url, json=payload) as resp:
                        if resp.status == 200:
                            return await resp.json()
                        body = await resp.text()
                        retry_after = resp.headers.get("Retry-After")
                        retryable = resp.status >= 500 or resp.status in (408, 409, 429)
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    body, retryable = str(e), True
            if not retryable:
                if '"content_filter"' in body:
                    raise ContentFiltered(body[:200])
                if '"invalid_value"' in body and "input_audio" in body:
                    # One malformed media payload must not kill a whole run: it is treated like
                    # a filtered row (unparseable, so the label is None).
                    raise ContentFiltered(body[:200])
                raise RuntimeError(f"{self.provider} {path} failed: {body[:500]}")
            wait = float(retry_after) if retry_after else min(60, 2**attempt)
            await asyncio.sleep(wait + random.random() * 2)
        raise RuntimeError(
            f"{self.provider} {path} failed after {MAX_RETRIES} retries: {body[:500]}"
        )

    async def chat(
        self,
        messages: list,
        tag: str,
        reasoning_effort: str = "none",
        max_completion_tokens: int = 2000,
        use_cache: bool = True,
        model: str = None,
    ) -> str:
        """Send a chat request and return the reply text.

        A cached reply is returned without a request and logged at zero cost. A request that
        the content filter refuses, or that is rejected for a malformed audio payload, returns
        an empty string and is cached as such.

        Args:
            messages: Chat messages in the OpenAI format.
            tag: Label under which the call is recorded in the cost log.
            reasoning_effort: Value of the `reasoning_effort` field of the request; a falsy
                value leaves the field out.
            max_completion_tokens: Output-token limit of the reply.
            use_cache: Whether to return a cached reply when there is one; the reply to a
                request is stored either way.
            model: Model or deployment name; `config.CHAT_MODEL` when omitted.

        Raises:
            BudgetExceeded: If the logged spend has reached the cap when a request is due.
            RuntimeError: If the Azure credentials are not set, the request is rejected, or it
                still fails after `MAX_RETRIES` attempts.
        """
        model = model or config.CHAT_MODEL
        payload = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        key = request_key(model, payload)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                self.ledger.record(
                    model, tag, hit["input_tokens"], hit["output_tokens"], cached=True
                )
                return hit["response"]
        self.ledger.check()
        try:
            data = await self._post("chat/completions", payload)
        except ContentFiltered:
            self.cache.put(key, model, "", 0, 0)
            return ""
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        itok, otok = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        self.ledger.record(model, tag, itok, otok)
        self.cache.put(key, model, text, itok, otok)
        return text

    async def embed(self, texts: list, tag: str) -> list:
        """Embed a batch of texts with `config.EMBED_MODEL` and return one vector per text.

        The call is not cached: embedding jobs checkpoint at file level.
        """
        self.ledger.check()
        payload = {"model": config.EMBED_MODEL, "input": texts}
        data = await self._post("embeddings", payload)
        usage = data.get("usage", {})
        self.ledger.record(config.EMBED_MODEL, tag, usage.get("prompt_tokens", 0), 0)
        vecs = [None] * len(texts)
        for item in data["data"]:
            vecs[item["index"]] = item["embedding"]
        return vecs


def run(coro):
    """Run a coroutine to completion; a synchronous convenience wrapper for scripts."""
    return asyncio.run(coro)


def parse_bool(response: str):
    """Parse the oracle's <True>/<False> reply.

    Returns:
        1 or 0, or None if the reply is unparseable (it names both values or neither).
    """
    r = response.strip().lower()
    has_t, has_f = "true" in r, "false" in r
    if has_t and not has_f:
        return 1
    if has_f and not has_t:
        return 0
    return None
