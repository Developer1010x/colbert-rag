"""ColBERTv2 residual compression (Santhanam et al., 2022, Sec. 3.3).

Each 128-d token vector v is stored as
    t      = index of the nearest centroid C_t          (int32, 4 bytes, as in the paper)
    r~     = b-bit-per-dimension quantisation of the residual r = v - C_t   (16 B for b=1, 32 B for b=2)
and reconstructed as v~ = normalise(C_t + r~).

Quantisation follows the reference design: the residual values of a held-out sample are pooled,
2^b - 1 global quantile cut-offs split them into 2^b equally populated buckets, and each bucket is
represented by a "bucket weight" (the quantile at the bucket's midpoint). A value is encoded as its
bucket index and decoded as that bucket's weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .maxsim import l2_normalize


def num_centroids(n_embeddings: int) -> int:
    """|C| proportional to sqrt(#embeddings): the reference uses 2^floor(log2(16 * sqrt(N)))."""
    return 2 ** int(math.floor(math.log2(16 * math.sqrt(max(n_embeddings, 1)))))


def kmeans(x: torch.Tensor, k: int, iters: int = 20, seed: int = 0, chunk: int = 65536) -> torch.Tensor:
    """Spherical k-means (cosine) on unit vectors. Returns (k, dim) unit-norm centroids.

    Assignment uses the max dot product; empty clusters are re-seeded from random points.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = x.shape[0]
    if k >= n:
        return l2_normalize(x.clone().float())
    x = x.float()
    cent = x[torch.randperm(n, generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        assign = assign_codes(x, cent, chunk)
        sums = torch.zeros_like(cent).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        empty = counts == 0
        if empty.any():
            sums[empty] = x[torch.randint(0, n, (int(empty.sum()),), generator=g).to(x.device)]
        cent = l2_normalize(sums)
    return cent


def assign_codes(x: torch.Tensor, centroids: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Nearest centroid (max cosine) for each row of x."""
    out = [(x[i : i + chunk].float() @ centroids.T).argmax(dim=1) for i in range(0, x.shape[0], chunk)]
    return torch.cat(out) if out else torch.empty(0, dtype=torch.long, device=x.device)


@dataclass
class ResidualCodec:
    centroids: torch.Tensor  # (K, dim) float32
    nbits: int
    bucket_cutoffs: torch.Tensor  # (2^b - 1,)
    bucket_weights: torch.Tensor  # (2^b,)
    lo: float  # min / max residual value seen when fitting (used for the error bound)
    hi: float

    @property
    def dim(self) -> int:
        return self.centroids.shape[1]

    @classmethod
    def fit(cls, centroids: torch.Tensor, heldout: torch.Tensor, nbits: int) -> ResidualCodec:
        """Fit the bucket cut-offs/weights on residuals of a held-out sample of embeddings."""
        assert nbits in (1, 2, 4, 8), "nbits must divide 8"
        centroids = centroids.float().cpu()
        heldout = heldout.float().cpu()
        res = (heldout - centroids[assign_codes(heldout, centroids)]).flatten()
        nb = 2**nbits
        cut_q = torch.arange(1, nb, dtype=torch.float32) / nb
        w_q = (torch.arange(nb, dtype=torch.float32) + 0.5) / nb
        sample = res if res.numel() <= 2_000_000 else res[torch.randperm(res.numel())[:2_000_000]]
        return cls(
            centroids=centroids,
            nbits=nbits,
            bucket_cutoffs=torch.quantile(sample, cut_q),
            bucket_weights=torch.quantile(sample, w_q),
            lo=float(res.min()),
            hi=float(res.max()),
        )

    # ---- encode / decode -------------------------------------------------------------------
    def compress(self, v: torch.Tensor, device: torch.device | None = None) -> tuple[np.ndarray, np.ndarray]:
        """v: (n, dim) unit vectors -> (codes int32 (n,), packed residual bits uint8 (n, dim*b/8)).

        `device` only affects the nearest-centroid search (the expensive part).
        """
        v = v.float().cpu()
        dev = device or torch.device("cpu")
        codes = assign_codes(v.to(dev), self.centroids.to(dev), chunk=16384).cpu()
        res = v - self.centroids[codes]
        buckets = torch.bucketize(res, self.bucket_cutoffs).to(torch.uint8).numpy()  # (n, dim) in [0, 2^b)
        return codes.to(torch.int32).numpy(), pack_bits(buckets, self.nbits)

    def byte_lut(self) -> torch.Tensor:
        """(256, 8/b) table: packed byte value -> the bucket weights of the 8/b dimensions it holds.

        Decoding then becomes one gather per byte instead of unpacking individual bits.
        """
        if getattr(self, "_lut", None) is None:
            per_byte = 8 // self.nbits
            buckets = unpack_bits(np.arange(256, dtype=np.uint8)[:, None], self.nbits, per_byte)
            self._lut = self.bucket_weights[torch.from_numpy(buckets).long()]
        return self._lut

    def decompress(self, codes: np.ndarray, packed: np.ndarray) -> torch.Tensor:
        res = self.byte_lut()[torch.from_numpy(packed).long()].reshape(len(codes), self.dim)
        return l2_normalize(self.centroids[torch.from_numpy(codes).long()] + res)

    def bytes_per_vector(self) -> int:
        return 4 + self.dim * self.nbits // 8

    def max_dim_error(self) -> float:
        """Upper bound on |r_d - r~_d| for any residual value inside the fitted range [lo, hi].

        A value and its decoded bucket weight lie in the same bucket, so the error is at most that
        bucket's width (edges are lo, the cut-offs, hi).
        """
        edges = torch.cat([torch.tensor([self.lo]), self.bucket_cutoffs, torch.tensor([self.hi])])
        return float((edges[1:] - edges[:-1]).max())

    def state_dict(self) -> dict:
        return {
            "centroids": self.centroids,
            "nbits": self.nbits,
            "bucket_cutoffs": self.bucket_cutoffs,
            "bucket_weights": self.bucket_weights,
            "lo": self.lo,
            "hi": self.hi,
        }

    @classmethod
    def from_state_dict(cls, s: dict) -> ResidualCodec:
        return cls(**s)


def pack_bits(buckets: np.ndarray, nbits: int) -> np.ndarray:
    """(n, dim) uint8 values < 2^nbits  ->  (n, dim*nbits/8) uint8, most significant bit first."""
    n, dim = buckets.shape
    bits = np.unpackbits(buckets[..., None], axis=-1)[..., 8 - nbits :]  # (n, dim, nbits)
    return np.packbits(bits.reshape(n, dim * nbits), axis=-1)


def unpack_bits(packed: np.ndarray, nbits: int, dim: int) -> np.ndarray:
    n = packed.shape[0]
    bits = np.unpackbits(packed, axis=-1)[:, : dim * nbits].reshape(n, dim, nbits)
    weights = (1 << np.arange(nbits - 1, -1, -1)).astype(np.uint8)
    return (bits * weights).sum(-1).astype(np.uint8)
