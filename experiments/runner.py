"""Datasets and conditions bound to oracle functions for the engine runs.

Loads a processed dataset and its embeddings, caches the k-means strata, and provides the
gold masks and the asynchronous per-row oracle that the kernels call. The image size, the
number of strata and the oracle prompts follow UQE (Dai et al., 2024).
"""

import asyncio
import base64
import functools
import io
import json

import numpy as np
import pandas as pd

from mosaic import config
from mosaic.embed.text import load_embeddings
from mosaic.kernels.aggregation import cluster_embeddings
from mosaic.llm.client import OpenAIClient, parse_bool
from mosaic.oracle_prompts import CONDITIONS, oracle_messages

IMG_MAX_SIDE = 128  # UQE downsamples images to at most 128x128


@functools.lru_cache(maxsize=16384)
def image_b64(path: str) -> str:
    """Return the image, downsampled to IMG_MAX_SIDE, as a base64-encoded PNG."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((IMG_MAX_SIDE, IMG_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class Bench:
    """A processed dataset with its embeddings, strata, gold masks and oracles.

    Attributes:
        dataset: Name of the dataset.
        contents: Row contents (text, or the path of an image).
        labels: Hidden labels of the rows (for CLEVR, parsed from JSON).
        n: Number of rows.
    """

    def __init__(self, dataset: str):
        """Load data/processed/<dataset>.parquet; embeddings and strata load on first use."""
        self.dataset = dataset
        df = pd.read_parquet(config.PROC_DIR / f"{dataset}.parquet")
        self.contents = df["content"].tolist()
        self.labels = df["label"].tolist()
        if dataset == "clevr":
            self.labels = [json.loads(l) for l in self.labels]
        self.n = len(df)
        self._emb = None
        self._clusters = None

    @property
    def embeddings(self) -> np.ndarray:
        """Return the embeddings of the rows, loaded on first use."""
        if self._emb is None:
            self._emb = load_embeddings(self.dataset)
            assert len(self._emb) == self.n, f"embeddings {len(self._emb)} != rows {self.n}"
        return self._emb

    @property
    def clusters(self) -> np.ndarray:
        """Return the k-means strata (K = 10, as in UQE), cached on disk per dataset."""
        if self._clusters is None:
            path = config.EMB_DIR / self.dataset / "clusters.npy"
            if path.exists():
                self._clusters = np.load(path)
            else:
                self._clusters = cluster_embeddings(self.embeddings, config.N_STRATA, seed=0)
                np.save(path, self._clusters)
        return self._clusters

    def gt_mask(self, condition_key: str) -> np.ndarray:
        """Return the boolean gold mask of a condition over the rows."""
        gt = CONDITIONS[condition_key]["gt"]
        return np.array([gt(l) for l in self.labels], dtype=bool)

    def make_oracle(self, condition_key: str, client: OpenAIClient, tag: str):
        """Return the per-row True/False oracle of a condition, with the prompts of UQE.

        The CLEVR oracle runs at reasoning_effort='low', because counting objects needs
        reasoning (accuracy on spheres_gt_3 was 41.7% with 'none' and 90% with 'low');
        the text oracles run at 'none'.

        Args:
            condition_key: Key of the condition in CONDITIONS.
            client: Chat client that sends the prompts.
            tag: Tag of the calls in the cost log.

        Returns:
            An async function that maps a list of row indices to a list of verdicts (1, 0,
            or None for a reply that cannot be parsed).
        """
        cond = CONDITIONS[condition_key]
        where = cond["where"]
        effort = "low" if self.dataset == "clevr" else "none"

        async def one(i: int):
            if self.dataset == "clevr":
                msgs = oracle_messages("clevr", where, image_b64=image_b64(self.contents[i]))
            else:
                msgs = oracle_messages(self.dataset, where, content=self.contents[i])
            reply = await client.chat(msgs, tag=tag, reasoning_effort=effort)
            return parse_bool(reply)

        async def oracle_batch(indices: list):
            return list(await asyncio.gather(*[one(i) for i in indices]))

        return oracle_batch

    def make_gt_oracle(self, condition_key: str):
        """Return a zero-cost oracle that answers from the hidden labels.

        This is the setting in which UQE compares uniform and stratified sampling.
        """
        mask = self.gt_mask(condition_key)

        async def oracle_batch(indices: list):
            return [int(mask[i]) for i in indices]

        return oracle_batch


def append_result(path, record: dict):
    """Append a record as one JSON line to results/<path>."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / path, "a") as f:
        f.write(json.dumps(record) + "\n")
