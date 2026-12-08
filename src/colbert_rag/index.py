"""Index construction: encode the corpus, then build ColBERTv2 compressed indexes from it.

Layout of an index directory:
    meta.json              doc ids, doclens, encoder settings
    embeddings.pt          uncompressed float16 token embeddings (used by the exact baseline)
    plaid_<b>bit.pt        centroids + codec + int32 centroid ids + packed b-bit residuals
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .compression import ResidualCodec, kmeans, num_centroids
from .plaid import CompressedIndex


def encode_corpus(model, doc_ids: list[str], docs: list[str], out_dir: Path, batch_size: int = 32) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    emb, doclens = model.encode_docs(docs, batch_size=batch_size)
    secs = time.perf_counter() - t0
    torch.save({"embeddings": emb, "doclens": torch.tensor(doclens)}, out_dir / "embeddings.pt")
    meta = {
        "doc_ids": doc_ids,
        "num_docs": len(docs),
        "num_embeddings": int(emb.shape[0]),
        "dim": int(emb.shape[1]),
        "doc_maxlen": model.doc_maxlen,
        "query_maxlen": model.query_maxlen,
        "encode_seconds": round(secs, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return meta


def train_centroids(
    emb: torch.Tensor,
    device: torch.device,
    num_parts: int | None = None,
    kmeans_iters: int = 20,
    heldout_frac: float = 0.05,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """k-means centroids on a sample of the embeddings; returns (centroids, held-out slice, seconds)."""
    g = torch.Generator().manual_seed(seed)
    n = emb.shape[0]
    k = num_parts or num_centroids(n)
    perm = torch.randperm(n, generator=g)
    n_held = max(1, min(int(heldout_frac * n), 50_000))
    held, train = emb[perm[:n_held]].float(), emb[perm[n_held:]].float()
    # The reference samples ~16*sqrt(avg_doclen * num_docs) passages for k-means; small corpora
    # such as SciFact end up using (almost) everything, so we simply cap the training sample.
    train = train[: max(k * 256, 1)]
    t0 = time.perf_counter()
    centroids = kmeans(train.to(device), k, iters=kmeans_iters, seed=seed, chunk=16384).cpu()
    return centroids, held, time.perf_counter() - t0


def build_compressed(
    emb: torch.Tensor,
    doclens: list[int] | np.ndarray,
    nbits: int,
    device: torch.device,
    centroids: tuple[torch.Tensor, torch.Tensor, float] | None = None,
) -> tuple[CompressedIndex, dict]:
    """Fit the residual codec on the held-out slice, then compress every embedding.

    `centroids` is the output of `train_centroids`; pass it to share one k-means run between
    several bit widths.
    """
    cent, held, t_kmeans = centroids or train_centroids(emb, device)
    k = cent.shape[0]
    codec = ResidualCodec.fit(cent, held, nbits)
    t0 = time.perf_counter()
    codes, packed = codec.compress(emb, device=device)
    t_compress = time.perf_counter() - t0
    index = CompressedIndex(codec, codes, packed, np.asarray(doclens))
    stats = {
        "num_centroids": k,
        "kmeans_seconds": round(t_kmeans, 1),
        "compress_seconds": round(t_compress, 1),
    }
    return index, stats


def save_compressed(index: CompressedIndex, path: Path, stats: dict) -> None:
    torch.save(
        {
            "codec": index.codec.state_dict(),
            "codes": torch.from_numpy(index.codes),
            "packed": torch.from_numpy(index.packed),
            "doclens": torch.from_numpy(index.doclens),
            "stats": stats,
        },
        path,
    )


def load_compressed(path: Path) -> tuple[CompressedIndex, dict]:
    s = torch.load(path, weights_only=False)
    codec = ResidualCodec.from_state_dict(s["codec"])
    return CompressedIndex(codec, s["codes"].numpy(), s["packed"].numpy(), s["doclens"].numpy()), s["stats"]


def reconstruction_report(index: CompressedIndex, emb: torch.Tensor, sample: int = 100_000) -> dict:
    """Cosine between original and decompressed vectors on a random sample of tokens."""
    rows = np.random.default_rng(0).choice(emb.shape[0], size=min(sample, emb.shape[0]), replace=False)
    rec = index.codec.decompress(index.codes[rows], index.packed[rows])
    cos = (rec * emb[torch.from_numpy(rows)].float()).sum(-1)
    return {
        "mean_cosine": float(cos.mean()),
        "p01_cosine": float(torch.quantile(cos, 0.01)),
        "bytes_per_vector": index.codec.bytes_per_vector(),
        "fp16_bytes_per_vector": emb.shape[1] * 2,
        "compression_ratio_vs_fp16": round(emb.shape[1] * 2 / index.codec.bytes_per_vector(), 2),
        "max_dim_error_bound": index.codec.max_dim_error(),
    }
