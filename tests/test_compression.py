import numpy as np
import pytest
import torch

from colbert_rag.compression import (
    ResidualCodec,
    assign_codes,
    kmeans,
    num_centroids,
    pack_bits,
    unpack_bits,
)


@pytest.mark.parametrize("nbits", [1, 2, 4])
def test_pack_unpack_roundtrip(nbits):
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2**nbits, size=(13, 128), dtype=np.uint8)
    packed = pack_bits(b, nbits)
    assert packed.shape == (13, 128 * nbits // 8)
    assert np.array_equal(unpack_bits(packed, nbits, 128), b)


def test_num_centroids_formula():
    assert num_centroids(1_000_000) == 2**13  # 16 * 1000 = 16000 -> log2 = 13.97 -> 2^13
    assert num_centroids(1_100_000) == 2**14  # 16 * 1048.8 = 16781 -> log2 = 14.04 -> 2^14
    assert num_centroids(900_000) == 2**13  # 16 * 948.7 = 15179 -> floor(log2) = 13


def test_kmeans_recovers_separated_clusters(clustered_corpus):
    x, _ = clustered_corpus
    c = kmeans(x, 16, iters=25)
    assert torch.allclose(c.norm(dim=-1), torch.ones(16), atol=1e-5)
    # each point should be closer to its centroid than the average point is to a random centroid
    a = assign_codes(x, c)
    assert (x * c[a]).sum(-1).mean() > (x @ c.T).mean() + 0.3


def _codec(x, nbits, k=16):
    c = kmeans(x, k, iters=10)
    return ResidualCodec.fit(c, x, nbits)


@pytest.mark.parametrize("nbits", [1, 2])
def test_roundtrip_error_bound(clustered_corpus, nbits):
    x, _ = clustered_corpus
    codec = _codec(x, nbits)
    codes, packed = codec.compress(x)
    assert codes.dtype == np.int32 and packed.shape == (len(x), 32 * nbits // 8)
    # Per-dimension residual error is bounded by the widest bucket (values lie inside [lo, hi]).
    res = x - codec.centroids[torch.from_numpy(codes).long()]
    buckets = torch.from_numpy(unpack_bits(packed, nbits, 32)).long()
    err = (res - codec.bucket_weights[buckets]).abs()
    assert err.max().item() <= codec.max_dim_error() + 1e-6
    # Decompressed vectors are unit-norm and close to the originals.
    rec = codec.decompress(codes, packed)
    assert torch.allclose(rec.norm(dim=-1), torch.ones(len(x)), atol=1e-5)
    assert (rec * x).sum(-1).min().item() > 0.5


def test_more_bits_less_error(clustered_corpus):
    x, _ = clustered_corpus
    c = kmeans(x, 16, iters=10)
    cos = {}
    for nbits in (1, 2, 4):
        codec = ResidualCodec.fit(c, x, nbits)
        rec = codec.decompress(*codec.compress(x))
        cos[nbits] = (rec * x).sum(-1).mean().item()
    assert cos[1] < cos[2] < cos[4]
    # and every codec beats "centroid only" (no residual at all)
    centroid_only = (c[assign_codes(x, c)] * x).sum(-1).mean().item()
    assert cos[1] > centroid_only


def test_bytes_per_vector_matches_paper_layout():
    c = torch.nn.functional.normalize(torch.randn(8, 128), dim=-1)
    for nbits, expected in ((1, 20), (2, 36)):  # ColBERTv2 Sec 3.3: 4-byte id + 16 / 32 bytes
        codec = ResidualCodec(c, nbits, torch.zeros(2**nbits - 1), torch.zeros(2**nbits), -1.0, 1.0)
        assert codec.bytes_per_vector() == expected


@pytest.mark.parametrize("nbits", [1, 2, 4])
def test_lut_decompress_matches_bit_unpacking(clustered_corpus, nbits):
    x, _ = clustered_corpus
    codec = _codec(x, nbits)
    codes, packed = codec.compress(x)
    buckets = torch.from_numpy(unpack_bits(packed, nbits, 32)).long()
    reference = torch.nn.functional.normalize(
        codec.centroids[torch.from_numpy(codes).long()] + codec.bucket_weights[buckets], dim=-1
    )
    assert torch.allclose(codec.decompress(codes, packed), reference, atol=1e-6)
