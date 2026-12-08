"""PLAID-style search over a ColBERTv2 compressed index (Santhanam et al., 2022, arXiv:2205.09707).

Stage 1  candidate generation:   S_cq = C Q^T. For each query token take its top-`nprobe`
                                 centroids; candidates = every passage with a token in one of them.
Stage 2  centroid interaction    approximate each candidate token by its centroid, drop tokens
         with pruning:           whose best centroid score max_j S_cq[c, j] < t_cs, MaxSim -> top ndocs.
Stage 3  centroid interaction    same, without pruning, over the ndocs survivors -> top ndocs/4.
         without pruning:
Stage 4  final ranking:          decompress the residuals of the survivors and rank by exact MaxSim.

Stages 1-3 never touch residuals: they only need the int32 centroid id of each token, which is why
the paper calls the centroids a "free" first-pass index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .compression import ResidualCodec
from .maxsim import maxsim_batch, pad_ragged


@dataclass
class PlaidConfig:
    """Defaults follow PLAID Table 2 for k=100 (nprobe=2, t_cs=0.45, ndocs=1024)."""

    nprobe: int = 2
    t_cs: float = 0.45
    ndocs: int = 1024


class CompressedIndex:
    def __init__(self, codec: ResidualCodec, codes: np.ndarray, packed: np.ndarray, doclens: np.ndarray):
        self.codec, self.codes, self.packed = codec, codes, packed
        self.doclens = np.asarray(doclens, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.doclens)])
        k = codec.centroids.shape[0]
        # Padded centroid ids per passage; padding points at an extra "sentinel" centroid (id K).
        codes_t = torch.from_numpy(codes.astype(np.int64))
        padded, mask = pad_ragged(codes_t.unsqueeze(-1), self.doclens)
        self.doc_codes = padded.squeeze(-1).masked_fill(~mask, k)  # (N, Lmax)
        # Inverted lists: centroid id -> sorted unique passage ids that contain it.
        pids = np.repeat(np.arange(len(self.doclens)), self.doclens)
        order = np.lexsort((pids, codes))
        c_sorted, p_sorted = codes[order], pids[order]
        keep = np.ones(len(c_sorted), dtype=bool)
        keep[1:] = (c_sorted[1:] != c_sorted[:-1]) | (p_sorted[1:] != p_sorted[:-1])
        c_sorted, p_sorted = c_sorted[keep], p_sorted[keep]
        bounds = np.searchsorted(c_sorted, np.arange(k + 1))
        self.ivf_pids = torch.from_numpy(p_sorted.astype(np.int64))
        self.ivf_bounds = torch.from_numpy(bounds.astype(np.int64))

    @property
    def num_docs(self) -> int:
        return len(self.doclens)

    def nbytes(self) -> dict[str, int]:
        return {
            "codes": self.codes.nbytes,
            "residuals": self.packed.nbytes,
            "centroids": self.codec.centroids.numel() * 4,
            "ivf": self.ivf_pids.numel() * 4 + self.ivf_bounds.numel() * 8,
            "doclens": self.doclens.size * 4,
        }

    def decompress_docs(self, pids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct the token embeddings of the given passages as a padded batch."""
        pids_np = pids.cpu().numpy()
        lens = self.doclens[pids_np]
        # Vectorised concatenation of arange(offsets[p], offsets[p+1]) over all requested passages.
        rows = np.repeat(self.offsets[pids_np] - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        rows += np.arange(lens.sum())
        vecs = self.codec.decompress(self.codes[rows], self.packed[rows])
        return pad_ragged(vecs, self.doclens[pids_np])


class PlaidSearcher:
    def __init__(self, index: CompressedIndex, config: PlaidConfig | None = None):
        self.index, self.config = index, config or PlaidConfig()
        self.centroids = index.codec.centroids.float()

    def _centroid_scores(self, pids: torch.Tensor, s_cq: torch.Tensor, prune: float | None) -> torch.Tensor:
        """Approximate MaxSim where every doc token is replaced by its centroid's score row."""
        k = s_cq.shape[0]
        table = torch.cat([s_cq, torch.full((1, s_cq.shape[1]), float("-inf"))])  # sentinel row K
        if prune is not None:
            table[:k][s_cq.max(dim=1).values < prune] = float("-inf")
        sims = table[self.index.doc_codes[pids]]  # (n, Lmax, Lq)
        best = sims.max(dim=1).values
        best = torch.where(torch.isinf(best), torch.zeros_like(best), best)
        return best.sum(dim=1)

    def candidates(self, s_cq: torch.Tensor) -> torch.Tensor:
        """Stage 1: union of the inverted lists of each query token's top-nprobe centroids."""
        nprobe = min(self.config.nprobe, s_cq.shape[0])
        cells = torch.unique(torch.topk(s_cq, nprobe, dim=0).indices.flatten())
        b = self.index.ivf_bounds
        lists = [self.index.ivf_pids[b[c] : b[c + 1]] for c in cells.tolist()]
        return torch.unique(torch.cat(lists)) if lists else torch.empty(0, dtype=torch.long)

    def search(self, q: torch.Tensor, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        q = q.float().cpu()
        cfg = self.config
        s_cq = self.centroids @ q.T  # (K, Lq)
        pids = self.candidates(s_cq)
        if len(pids) == 0:
            return pids, torch.empty(0)
        # Stage 2: centroid interaction with pruning.
        approx = self._centroid_scores(pids, s_cq, prune=cfg.t_cs)
        pids = pids[torch.topk(approx, min(cfg.ndocs, len(pids))).indices]
        # Stage 3: centroid interaction without pruning.
        approx = self._centroid_scores(pids, s_cq, prune=None)
        pids = pids[torch.topk(approx, min(max(cfg.ndocs // 4, k), len(pids))).indices]
        # Stage 4: decompress residuals and compute exact MaxSim on the reconstructed vectors.
        docs, mask = self.index.decompress_docs(pids)
        scores = maxsim_batch(q, docs, mask)
        top = torch.topk(scores, min(k, len(pids)))
        return pids[top.indices], top.values
