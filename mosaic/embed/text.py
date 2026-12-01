"""Embed the text datasets with OpenAI text-embedding-3-large at 1,024 dimensions.

1,024 is the size of the voyage-2 embeddings of UQE (Dai et al., 2024); the model's native
size is 3,072. Reads the `content` column of data/processed/<dataset>.parquet and writes
embeddings/<dataset>/shard_XXXX.npy (SHARD rows each). The job is sharded and resumable:
shards that exist are skipped. It calls the OpenAI API, so it needs OPENAI_API_KEY, and its
cost goes to the cost log. Without arguments it embeds imdb, abcd and airdialog.

Usage:
    python -m mosaic.embed.text <dataset> [...]   # e.g. ext/civil_comments
"""

import asyncio
import sys

import numpy as np
import pandas as pd

from mosaic import config
from mosaic.llm.client import OpenAIClient

DIM = 1024
SHARD = 4096  # rows per checkpoint shard
BATCH = 512  # rows per API request (fewer requests => fewer 429s)
MAX_CHARS = 28_000  # stay under the 8191-token embedding input limit


async def embed_dataset(name: str):
    """Embed the `content` column of one dataset shard by shard, skipping the shards that exist.

    Each text is cut to `MAX_CHARS` characters. The spending cap is checked before each shard.
    """
    df = pd.read_parquet(config.PROC_DIR / f"{name}.parquet", columns=["content"])
    texts = df["content"].str.slice(0, MAX_CHARS).tolist()
    out_dir = config.EMB_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAIClient(concurrency=8, provider="openai")

    async def embed_batch(batch):
        vecs = await client._post(
            "embeddings", {"model": config.EMBED_MODEL, "input": batch, "dimensions": DIM}
        )
        client.ledger.record(
            config.EMBED_MODEL, f"embed/{name}", vecs.get("usage", {}).get("prompt_tokens", 0), 0
        )
        out = [None] * len(batch)
        for item in vecs["data"]:
            out[item["index"]] = item["embedding"]
        return out

    n_shards = (len(texts) + SHARD - 1) // SHARD
    for si in range(n_shards):
        shard_path = out_dir / f"shard_{si:04d}.npy"
        if shard_path.exists():
            continue
        chunk = texts[si * SHARD : (si + 1) * SHARD]
        client.ledger.check()
        batches = [chunk[i : i + BATCH] for i in range(0, len(chunk), BATCH)]
        results = await asyncio.gather(*[embed_batch(b) for b in batches])
        arr = np.array([v for r in results for v in r], dtype=np.float32)
        tmp = shard_path.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(shard_path)
        print(
            f"[{name}] shard {si + 1}/{n_shards} done (spent ${client.ledger.spent():.2f})",
            flush=True,
        )
    await client.close()


def load_embeddings(name: str) -> np.ndarray:
    """Load the embedding shards of a dataset, in order, as one array."""
    out_dir = config.EMB_DIR / name
    shards = sorted(out_dir.glob("shard_*.npy"))
    return np.concatenate([np.load(s) for s in shards], axis=0)


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["imdb", "abcd", "airdialog"]:
        asyncio.run(embed_dataset(ds))
