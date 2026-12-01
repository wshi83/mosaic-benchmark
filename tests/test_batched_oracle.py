"""Tests of the batched oracle, the bootstrap intervals and the Speech Commands download.

The download test covers the checksum check of the shards. No test calls an API.
"""

import asyncio

import numpy as np
import pytest

from mosaic.kernels.aggregation import cluster_embeddings, estimate_mean, stratified_sample
from mosaic.llm.batched import make_batched_oracle, parse_batch_reply
from mosaic.stats import coverage_experiment, stratified_bootstrap_ci
from tests.test_kernels import make_synthetic


def test_parse_batch_reply():
    assert parse_batch_reply("[0, 1, 0]", 3) == [0, 1, 0]
    assert parse_batch_reply("Here you go: [1,1,0,1]", 4) == [1, 1, 0, 1]
    assert parse_batch_reply("[0, 1]", 3) == [0, 1, None]  # short reply padded
    assert parse_batch_reply("[0, 1, 0, 1]", 3) == [0, 1, 0]  # long reply truncated
    assert parse_batch_reply("no list here", 2) == [None, None]
    assert parse_batch_reply("[0, 2, 1]", 3) == [0, None, 1]  # non-binary rejected


class FakeBatchClient:
    """Fake client that echoes labels from a gold array, as a perfectly calibrated oracle would."""

    def __init__(self, labels):
        self.labels = labels
        self.calls = 0

    async def chat(
        self, messages, tag, model=None, reasoning_effort="none", max_completion_tokens=4000
    ):
        self.calls += 1
        # Recover the global row ids that the row_text closure put into the item text.
        content = messages[1]["content"]
        texts = [p["text"] for p in content if p["type"] == "text"]
        rows = [int(t.split("row=")[1].split()[0]) for t in texts]
        return str([int(self.labels[r]) for r in rows])


def test_batched_oracle_preserves_estimator_unbiasedness():
    emb, labels = make_synthetic(n=3000, seed=5)
    clusters = cluster_embeddings(emb, 10, seed=0)
    client = FakeBatchClient(labels)
    oracle = make_batched_oracle(client, "cond", lambda i: f"row={i} text", "t", batch_size=16)
    ests = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        s = stratified_sample(clusters, 128, rng)
        f = np.array(asyncio.run(oracle(s.tolist())), dtype=float)
        ests.append(estimate_mean(s, f, clusters) * len(labels))
    err = abs(np.mean(ests) - labels.sum()) / labels.sum()
    assert err < 0.05  # unbiased through the batch transport
    assert client.calls == 30 * 8  # 128/16 chunks per trial


def test_bootstrap_ci_and_coverage():
    emb, labels = make_synthetic(n=4000, seed=9)
    clusters = cluster_embeddings(emb, 10, seed=0)
    rng = np.random.default_rng(0)
    s = stratified_sample(clusters, 256, rng)
    ci = stratified_bootstrap_ci(s, labels[s].astype(float), clusters, len(labels), n_boot=300)
    assert ci[0.90][0] < ci[0.90][1]
    assert ci[0.95][0] <= ci[0.90][0] and ci[0.90][1] <= ci[0.95][1]
    cov, mean_err = coverage_experiment(labels.astype(bool), clusters, budget=256, n_runs=60)
    assert cov[0.95] > 0.80  # coverage in the right ballpark
    assert mean_err < 0.25


def test_speech_commands_fetches_missing_shards_from_the_release(tmp_path, monkeypatch):
    """Check that only missing Speech Commands shards are fetched and every shard is verified.

    A missing shard is fetched from the release of this repository under its asset name, a
    shard already in place is not fetched again, and every shard is checked by SHA-256, so a
    corrupted one fails.
    """
    import hashlib

    from mosaic.data import download as dl

    data = {f"v0.02/train/000{i}.parquet": bytes([i]) * 64 for i in range(2)}
    monkeypatch.setattr(
        dl, "SPEECH_SHA256", {f: hashlib.sha256(b).hexdigest() for f, b in data.items()}
    )
    (tmp_path / "v0.02/train").mkdir(parents=True)
    (tmp_path / "v0.02/train/0000.parquet").write_bytes(data["v0.02/train/0000.parquet"])
    fetched = []

    def fake_fetch(url, out):
        fetched.append(url)
        out.write_bytes(data["v0.02/train/0001.parquet"])

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    dl.speech_commands(tmp_path)
    assert fetched == [f"{dl.RELEASE}/speech_commands-v0.02-train-0001.parquet"]
    (tmp_path / "v0.02/train/0001.parquet").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="sha256"):
        dl.speech_commands(tmp_path)
