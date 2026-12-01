"""Tests of the two UQE kernels on synthetic data (no API calls).

The data follow the setting of UQE (Dai et al., 2024): embeddings form clusters, and the
positive label is correlated with cluster membership, which is where stratified sampling
reduces variance and a linear surrogate can learn.
"""

import asyncio

import numpy as np
import pytest

from mosaic.kernels.aggregation import (
    aggregate_count,
    cluster_embeddings,
    estimate_mean,
    stratified_sample,
)
from mosaic.kernels.retrieval import f1_score_retrieval, retrieve


def make_synthetic(n=5000, dim=16, n_clusters=8, n_pos_clusters=2, seed=0):
    """Generate clustered embeddings with the positives concentrated in a few clusters.

    This is the regime that UQE assumes: conditions correlate with neighborhoods in embedding
    space.

    Returns:
        The embeddings (n x dim, float32) and the 0/1 label of every row.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim)) * 4
    assign = rng.integers(0, n_clusters, size=n)
    emb = centers[assign] + rng.normal(size=(n, dim))
    cluster_pos_prob = np.full(n_clusters, 0.02)
    cluster_pos_prob[rng.choice(n_clusters, size=n_pos_clusters, replace=False)] = 0.9
    labels = (rng.uniform(size=n) < cluster_pos_prob[assign]).astype(int)
    return emb.astype(np.float32), labels


def gt_oracle(labels):
    async def oracle_batch(idx):
        return [int(labels[i]) for i in idx]

    return oracle_batch


def test_stratified_estimator_unbiased_and_lower_variance():
    emb, labels = make_synthetic()
    n = len(labels)
    true_count = labels.sum()
    clusters = cluster_embeddings(emb, 10, seed=0)

    strat_est, unif_est = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        s = stratified_sample(clusters, 128, rng)
        strat_est.append(estimate_mean(s, labels[s].astype(float), clusters) * n)
        u = rng.choice(n, size=128, replace=False)
        unif_est.append(labels[u].mean() * n)

    strat_est, unif_est = np.array(strat_est), np.array(unif_est)
    # Unbiasedness: the mean is within 3 standard errors of the truth.
    se = strat_est.std() / np.sqrt(len(strat_est))
    assert abs(strat_est.mean() - true_count) < 3 * se + 1e-9
    # Stratified sampling clearly reduces the variance against uniform sampling, as UQE reports.
    assert strat_est.std() < 0.8 * unif_est.std()


def test_aggregate_count_end_to_end():
    emb, labels = make_synthetic(seed=1)
    est, sample_idx, fv = asyncio.run(
        aggregate_count(emb, gt_oracle(labels), budget=256, n_strata=10, seed=7)
    )
    rel_err = abs(est - labels.sum()) / labels.sum()
    assert len(sample_idx) == 256
    assert rel_err < 0.5  # single-trial bound


def test_online_learning_beats_uniform_recall():
    emb, labels = make_synthetic(n=4000, n_pos_clusters=1, seed=2)
    budget = 256
    positives, labeled, history = asyncio.run(
        retrieve(emb, gt_oracle(labels), budget=budget, seed=3)
    )
    found = sum(labels[i] for i in labeled)
    # Uniform sampling would find about budget * pos_rate positives in expectation.
    expected_uniform = budget * labels.mean()
    assert found > 2 * expected_uniform
    assert len(labeled) == budget
    f1 = f1_score_retrieval(positives, labels.astype(bool))
    assert 0 < f1 <= 1


def test_f1_perfect_retrieval():
    gt = np.zeros(100, dtype=bool)
    gt[:10] = True
    assert f1_score_retrieval(np.arange(10), gt) == pytest.approx(1.0)
    # Budget-capped recall: retrieving 5 true positives out of 10 with B = 5 is perfect.
    assert f1_score_retrieval(np.arange(5), gt, budget=5) == pytest.approx(1.0)
    # Without the cap, the same retrieval is penalized.
    assert f1_score_retrieval(np.arange(5), gt) < 1.0
