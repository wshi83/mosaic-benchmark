"""GROUP BY kernel of UQE (Dai et al., 2024): taxonomy building and per-row classification.

1. Taxonomy: `taxonomy_budget` representative rows (16 in `mosaic.config`) go into one prompt
   (UQE's "Building taxonomy" prompt), and the group names are parsed from the reply.
2. Classification: per-row prompts (UQE's "Group-wise conditional aggregation" prompt) over
   a stratified sample; each group's population count is estimated with the same
   self-normalized estimator as aggregation.
"""

import re

import numpy as np

from mosaic.kernels.aggregation import stratified_sample


def parse_taxonomy(response: str) -> list:
    """Parse the 'group name,count' lines of a taxonomy-building reply.

    The name is the text before the last comma of a line. Lines without a comma, separator
    rows and placeholder names ("group", "group 1", "...") are skipped.

    Returns:
        The distinct group names, compared without regard to case, in order of first
        appearance.
    """
    groups = []
    for line in response.splitlines():
        line = line.strip().strip('()"')
        if not line or "," not in line:
            continue
        name = line.rsplit(",", 1)[0].strip().strip('"').strip()
        if (
            name
            and name.lower() not in ("group", "...")
            and not name.startswith("---")
            and not re.fullmatch(r"group\s*\d+", name, re.IGNORECASE)
        ):
            groups.append(name)
    # Drop duplicates and keep the order.
    seen, out = set(), []
    for g in groups:
        if g.lower() not in seen:
            seen.add(g.lower())
            out.append(g)
    return out


def parse_category_indices(response: str, n_categories: int) -> list:
    """Parse a '[0, 3]'-style reply into category indices, dropping any index >= `n_categories`."""
    return [int(x) for x in re.findall(r"\d+", response) if int(x) < n_categories]


async def group_by(
    embeddings: np.ndarray,
    clusters: np.ndarray,
    taxonomy_call,
    classify_batch,
    taxonomy_budget: int,
    classify_budget: int,
    limit: int = 10,
    seed: int = 0,
):
    """Build a taxonomy, classify a stratified sample and estimate the size of each group.

    Args:
        embeddings: One embedding per table row; only the number of rows is used.
        clusters: Cluster id of every row.
        taxonomy_call: Async callable that takes the row indices of the taxonomy sample, puts
            them in one batch prompt and returns the reply text.
        classify_batch: Async callable that takes a list of row indices and the list of
            group names and returns, for each row, the indices of the groups it belongs to.
        taxonomy_budget: Number of rows in the taxonomy prompt.
        classify_budget: Number of rows classified.
        limit: Number of groups returned.
        seed: Seed of the sampling generator.

    Returns:
        The `limit` largest groups as (group_name, estimated_count) pairs, in descending
        order of the count.

    Raises:
        RuntimeError: If no group name is parsed from the taxonomy reply.
    """
    n = len(embeddings)
    rng = np.random.default_rng(seed)

    tax_sample = stratified_sample(clusters, taxonomy_budget, rng)
    taxonomy = parse_taxonomy(await taxonomy_call(tax_sample.tolist()))
    if not taxonomy:
        raise RuntimeError("taxonomy building returned no groups")

    cls_sample = stratified_sample(clusters, classify_budget, rng)
    assignments = await classify_batch(cls_sample.tolist(), taxonomy)

    # Weighted population estimate per group, with the weights of the aggregation estimator.
    sample_clusters = clusters[cls_sample]
    cluster_size = dict(zip(*np.unique(clusters, return_counts=True)))
    in_sample = dict(zip(*np.unique(sample_clusters, return_counts=True)))
    w = np.array([cluster_size[c] / in_sample[c] for c in sample_clusters])
    w = w / w.sum()

    counts = np.zeros(len(taxonomy))
    for wi, cats in zip(w, assignments):
        for c in cats:
            counts[c] += wi
    est = [(taxonomy[k], counts[k] * n) for k in range(len(taxonomy))]
    est.sort(key=lambda x: -x[1])
    return est[:limit]
