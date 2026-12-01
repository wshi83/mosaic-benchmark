"""Batched oracle: several rows per prompt.

Wraps a condition's per-row oracle as prompts over chunks of rows. The sampling and the
estimator are unchanged, since one verdict per row comes back, so the estimator stays
unbiased; only the way the oracle is called changes. In the UQE validation, long-context
judgments over batches of 50 were better calibrated than independent per-row calls on
CLEVR counting.

Reply format, as pre-registered: a JSON list of 0/1 with one entry per numbered row.
"""

import json
import re

BATCH_SYSTEM = (
    "You will be shown {n} numbered items. For EACH item, decide whether {where_clause}. "
    "Reply with ONLY a JSON array of {n} integers (1 if the condition holds for that "
    "item, 0 otherwise), in item order. Example for 3 items: [0, 1, 0]"
)


def parse_batch_reply(reply: str, n: int):
    """Parse a JSON array of 0/1 verdicts, tolerating prose around it.

    Returns:
        A list of `n` verdicts: 0, 1, or None for an entry that is neither, for an entry
        missing from a short reply, and for every entry when no array can be parsed.
    """
    m = re.search(r"\[[\s\d,]*\]", reply)
    if not m:
        return [None] * n
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [None] * n
    out = [int(x) if x in (0, 1) else None for x in arr]
    if len(out) < n:
        out += [None] * (n - len(out))
    return out[:n]


def make_batched_oracle(
    client,
    where_clause: str,
    row_text,
    tag: str,
    batch_size: int = 32,
    model: str = None,
    reasoning_effort: str = "none",
    max_completion_tokens: int = 4000,
):
    """Return an oracle that judges the rows in chunks of `batch_size`, one prompt per chunk.

    Args:
        client: Client whose `chat` coroutine sends the messages.
        where_clause: Condition to judge, inserted into `BATCH_SYSTEM`.
        row_text: Callable that takes a row index and returns the content of that row: a
            string (text datasets), or a list of message content parts for multimodal rows
            (the dicts are passed through).
        tag: Label under which the calls are recorded in the cost log.
        batch_size: Number of rows per prompt.
        model: Model name, passed to `client.chat`.
        reasoning_effort: Reasoning setting, passed to `client.chat`.
        max_completion_tokens: Output-token limit of each reply.

    Returns:
        An async callable that takes a list of row indices and returns one verdict per
        index: 0, 1 or None.
    """

    async def oracle_batch(indices: list):
        results = []
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            system = BATCH_SYSTEM.format(n=len(chunk), where_clause=where_clause)
            parts = []
            for j, i in enumerate(chunk):
                content = row_text(i)
                if isinstance(content, str):
                    parts.append({"type": "text", "text": f"[Item {j}]: {content}"})
                else:  # multimodal: list of content parts
                    parts.append({"type": "text", "text": f"[Item {j}]:"})
                    parts.extend(content)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": parts}]
            reply = await client.chat(
                messages,
                tag=tag,
                model=model,
                reasoning_effort=reasoning_effort,
                max_completion_tokens=max_completion_tokens,
            )
            results.extend(parse_batch_reply(reply, len(chunk)))
        return results

    return oracle_batch
