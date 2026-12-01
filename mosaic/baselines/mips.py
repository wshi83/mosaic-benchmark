"""MIPS baseline of UQE (Dai et al., 2024): maximum inner-product search.

The search runs over the same embeddings that UQE uses. It is deterministic and applies to
retrieval only. The query vector is the embedding of the predicate text by the same text
embedder (for CLEVR, the CLIP text tower against the image embeddings).
"""

import numpy as np


def mips_retrieve(embeddings: np.ndarray, query_vec: np.ndarray, budget: int) -> np.ndarray:
    """Return the indices of the top-`budget` rows by inner product with the query.

    Rows and query are scaled to unit length first, so the ranking is by cosine similarity.
    """
    e = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    q = np.asarray(query_vec, dtype=np.float32).ravel()
    q = q / np.linalg.norm(q)
    scores = e @ q
    return np.argsort(-scores)[:budget]
