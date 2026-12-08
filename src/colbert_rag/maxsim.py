"""Late-interaction (MaxSim) scoring and exact brute-force search.

For a query Q (|q| x d) and a document D (|d| x d), both with L2-normalised rows,
ColBERT's relevance score is

    S(q, d) = sum_i max_j  Q_i . D_j

i.e. every query token picks its best-matching document token (cosine similarity,
because the rows are unit vectors) and the per-token maxima are summed.
"""

from __future__ import annotations

import torch


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Row-wise L2 normalisation along the last dimension."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def maxsim(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """MaxSim score between one query (|q| x dim) and one document (|d| x dim)."""
    return (q @ d.T).max(dim=1).values.sum()


def maxsim_batch(q: torch.Tensor, docs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MaxSim of one query against a padded batch of documents.

    q:    (Lq, dim)
    docs: (N, Ld, dim)   padded document embeddings
    mask: (N, Ld) bool   True for real tokens, False for padding
    returns (N,) scores
    """
    sim = torch.einsum("nld,qd->nlq", docs.to(q.dtype), q)  # (N, Ld, Lq)
    sim = sim.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    best = sim.max(dim=1).values  # (N, Lq): best doc token for each query token
    # A document with zero tokens would give -inf; treat it as score 0 for every query token.
    best = torch.where(torch.isinf(best), torch.zeros_like(best), best)
    return best.sum(dim=1)


def pad_ragged(vectors: torch.Tensor, doclens: list[int] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a packed (sum(doclens), dim) tensor into padded (N, max_len, dim) plus a mask."""
    doclens = torch.as_tensor(doclens, dtype=torch.long)
    n, max_len, dim = len(doclens), int(doclens.max()) if len(doclens) else 0, vectors.shape[-1]
    out = vectors.new_zeros((n, max_len, dim))
    mask = torch.arange(max_len).unsqueeze(0) < doclens.unsqueeze(1)
    out[mask] = vectors
    return out, mask


class ExactSearcher:
    """Brute-force MaxSim over every document: the quality ceiling and the latency baseline."""

    def __init__(self, docs: torch.Tensor, mask: torch.Tensor, chunk: int = 1024):
        self.docs, self.mask, self.chunk = docs, mask, chunk

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        q = q.float()
        parts = [
            maxsim_batch(q, self.docs[i : i + self.chunk].float(), self.mask[i : i + self.chunk])
            for i in range(0, len(self.docs), self.chunk)
        ]
        return torch.cat(parts)

    def search(self, q: torch.Tensor, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.scores(q)
        top = torch.topk(s, min(k, len(s)))
        return top.indices, top.values
