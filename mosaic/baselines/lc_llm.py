"""Long-context (lc-LLM) baseline of UQE (Dai et al., 2024).

A uniform subset of rows goes into the prompt of a long-context model together with the
task instruction.

- Aggregation: ask for the count over `subset_size` rows and scale by N/subset_size (UQE
  estimates the count of its lc-LLM baselines "based on groups of unbiased data samples that
  fed into the prompt").
- Retrieval: ask for the indices of the matching rows in the subset.
- Group-by: ask for the (group, count) table over the subset and scale the counts.
"""

import re

import numpy as np

from mosaic.kernels.groupby import parse_taxonomy


def format_rows(rows: list, header: str = "Dialog") -> str:
    """Join the rows into a prompt body, each under a `**<header> <i>**:` line, i from 0."""
    return "\n".join(f"**{header} {i}**:\n{r}" for i, r in enumerate(rows))


async def lc_aggregate_count(
    contents,
    chat,
    system_prompt: str,
    user_prefix: str,
    n_rows: int,
    subset_size: int,
    seed: int = 0,
    header: str = "Dialog",
    tag: str = "lc/agg",
):
    """Estimate a count from one long-context prompt over a uniform subset of rows.

    The last integer of the reply is read as the count within the subset and scaled by
    `n_rows` over the subset size.

    Args:
        contents: Text of every row of the table.
        chat: Async callable that takes (messages, tag) and returns the reply text.
        system_prompt: Task instruction, sent as the system message.
        user_prefix: Line placed before the rows in the user message.
        n_rows: Number of rows of the table.
        subset_size: Number of rows put into the prompt, capped at `n_rows`.
        seed: Seed of the uniform draw.
        header: Word that heads each row, as in `format_rows`.
        tag: Label passed to `chat`.

    Returns:
        A tuple (estimated_count, sample), where `sample` holds the row indices of the
        subset.

    Raises:
        ValueError: If the reply contains no number.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(subset_size, n_rows), replace=False)
    body = format_rows([contents[i] for i in sample], header=header)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{user_prefix}\n{body}"},
    ]
    reply = await chat(messages, tag)
    nums = re.findall(r"\d+", reply.replace(",", ""))
    if not nums:
        raise ValueError(f"lc-LLM returned no number: {reply[:200]}")
    count_in_subset = int(nums[-1])
    return count_in_subset / len(sample) * n_rows, sample


async def lc_retrieve(
    contents,
    chat,
    system_prompt: str,
    user_prefix: str,
    n_rows: int,
    subset_size: int,
    seed: int = 0,
    header: str = "dialog",
    tag: str = "lc/retr",
):
    """Retrieve the matching rows from one long-context prompt over a uniform subset of rows.

    The reply is parsed as a '[dialog_3, dialog_7]'-style list of positions in the subset;
    numbers beyond the subset size are ignored. The arguments are those of
    `lc_aggregate_count`.

    Returns:
        A tuple (positives, sample): the table indices of the listed rows, and the row
        indices of the subset.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(subset_size, n_rows), replace=False)
    body = format_rows([contents[i] for i in sample], header=header)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{user_prefix}\n{body}"},
    ]
    reply = await chat(messages, tag)
    local = {int(m) for m in re.findall(r"(?:_|\b)(\d+)", reply) if int(m) < len(sample)}
    positives = np.array([int(sample[i]) for i in sorted(local)], dtype=int)
    return positives, sample


MAX_IMAGES_PER_REQUEST = 50  # Azure hard limit


async def lc_vision(
    get_image_b64,
    chat,
    system_prompt: str,
    closing: str,
    n_rows: int,
    subset_size: int,
    seed: int = 0,
    tag: str = "lc/vision",
    mode: str = "count",
):
    """Run the long-context baseline over images (UQE's aggregation and retrieval on CLEVR).

    Azure caps requests at 50 images, so the subset is fed in chunks and the results are
    combined (counts are summed; UQE likewise estimates from groups of unbiased samples).
    Each image follows a text part `image_<j>:`, where j is its position in the request.

    Args:
        get_image_b64: Callable that takes a row index and returns the image as a base64
            string.
        chat: Async callable that takes (messages, tag) and returns the reply text.
        system_prompt: Task instruction, sent as the system message.
        closing: Text placed after the images of each request.
        n_rows: Number of rows of the table.
        subset_size: Number of images drawn, capped at `n_rows`.
        seed: Seed of the uniform draw.
        tag: Label passed to `chat`.
        mode: 'count' to estimate a count, 'retrieve' to return the matching rows.

    Returns:
        A tuple (estimate, sample) for mode='count' and (positives, sample) for
        mode='retrieve', where `sample` holds the row indices of the subset.

    Raises:
        ValueError: If a reply contains no number in mode='count'.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(subset_size, n_rows), replace=False)
    total_count, positives = 0, []
    for start in range(0, len(sample), MAX_IMAGES_PER_REQUEST):
        chunk = sample[start : start + MAX_IMAGES_PER_REQUEST].tolist()
        content = []
        for j, i in enumerate(chunk):
            content.append({"type": "text", "text": f"image_{j}:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{get_image_b64(i)}"},
                }
            )
        content.append({"type": "text", "text": closing})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        reply = await chat(messages, tag)
        if mode == "count":
            nums = re.findall(r"\d+", reply.replace(",", ""))
            if not nums:
                raise ValueError(f"lc-vision returned no number: {reply[:200]}")
            total_count += int(nums[-1])
        else:
            local = {int(m) for m in re.findall(r"(?:_|\b)(\d+)", reply) if int(m) < len(chunk)}
            positives.extend(chunk[i] for i in sorted(local))
    if mode == "count":
        return total_count / len(sample) * n_rows, sample
    return np.array(positives, dtype=int), sample


async def lc_group_by(
    contents,
    chat,
    system_prompt: str,
    user_prefix: str,
    n_rows: int,
    subset_size: int,
    seed: int = 0,
    header: str = "dialog",
    tag: str = "lc/groupby",
):
    """Estimate group sizes from one long-context prompt over a uniform subset of rows.

    The 'group,count' lines of the reply are read and the counts are scaled by `n_rows` over
    the subset size. If the reply has no such line, the group names are parsed with
    `parse_taxonomy` and the table is split evenly among them. The arguments are those of
    `lc_aggregate_count`.

    Returns:
        A tuple (groups, sample): the (group, estimated_population_count) pairs, and the row
        indices of the subset.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(subset_size, n_rows), replace=False)
    body = format_rows([contents[i] for i in sample], header=header)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{user_prefix}\n{body}"},
    ]
    reply = await chat(messages, tag)
    groups = []
    for line in reply.splitlines():
        m = re.match(r"^\s*\"?(.+?)\"?\s*,\s*(\d+)\s*$", line.strip())
        if m and m.group(1).lower() not in ("group 1", "group 2"):
            groups.append((m.group(1), int(m.group(2)) / len(sample) * n_rows))
    if not groups:  # fall back to name-only parsing with uniform mass
        names = parse_taxonomy(reply)
        groups = [(g, n_rows / max(len(names), 1)) for g in names]
    return groups, sample
