import numpy as np
import torch

from colbert_rag.compression import ResidualCodec, kmeans
from colbert_rag.maxsim import ExactSearcher, pad_ragged
from colbert_rag.plaid import CompressedIndex, PlaidConfig, PlaidSearcher


def _index(x, doclens, nbits=2, k=16, centroids=None):
    c = centroids if centroids is not None else kmeans(x, k, iters=15)
    codec = ResidualCodec.fit(c, x, nbits)
    codes, packed = codec.compress(x)
    return CompressedIndex(codec, codes, packed, doclens.numpy())


def test_inverted_lists_are_exact(clustered_corpus):
    x, doclens = clustered_corpus
    idx = _index(x, doclens)
    pids = np.repeat(np.arange(len(doclens)), doclens.numpy())
    for c in range(idx.codec.centroids.shape[0]):
        got = idx.ivf_pids[idx.ivf_bounds[c] : idx.ivf_bounds[c + 1]].numpy()
        assert np.array_equal(got, np.unique(pids[idx.codes == c]))


def test_lossless_codec_plaid_equals_exact(clustered_corpus):
    """Every vector is its own centroid -> residual 0 -> PLAID with no pruning == exact search."""
    x, doclens = clustered_corpus
    idx = _index(x, doclens, centroids=x.clone())
    cfg = PlaidConfig(nprobe=len(x), t_cs=-10.0, ndocs=10_000)
    plaid, exact = PlaidSearcher(idx, cfg), ExactSearcher(*pad_ragged(x, doclens))
    for seed in range(5):
        q = torch.nn.functional.normalize(
            torch.randn(8, 32, generator=torch.Generator().manual_seed(seed)), dim=-1
        )
        p_ids, p_s = plaid.search(q, k=10)
        e_ids, e_s = exact.search(q, k=10)
        assert torch.equal(p_ids, e_ids)
        assert torch.allclose(p_s, e_s, atol=1e-5)


def test_plaid_results_consistent_with_exact(clustered_corpus):
    """Default-style pruning on a 2-bit index: results are real docs, sorted, and agree with exact."""
    x, doclens = clustered_corpus
    idx = _index(x, doclens, nbits=2)
    plaid = PlaidSearcher(idx, PlaidConfig(nprobe=4, t_cs=0.3, ndocs=40))
    exact = ExactSearcher(*pad_ragged(x, doclens))
    g = torch.Generator().manual_seed(0)
    overlaps = []
    for d in range(0, 60, 6):  # queries = noisy copies of a document's tokens
        s, e = int(idx.offsets[d]), int(idx.offsets[d + 1])
        toks = x[s:e][:8]
        q = torch.nn.functional.normalize(toks + 0.1 * torch.randn(toks.shape, generator=g), dim=-1)
        p_ids, p_s = plaid.search(q, k=5)
        e_ids, e_s = exact.search(q, k=5)
        assert set(p_ids.tolist()) <= set(range(len(doclens)))  # PLAID returns real passages
        assert torch.all(p_s[:-1] >= p_s[1:])  # sorted by (approximate) MaxSim
        assert e_ids[0].item() in p_ids.tolist()  # the exact winner survives pruning + compression
        true_score_of_plaid_top1 = exact.scores(q)[p_ids[0]]
        assert true_score_of_plaid_top1 >= e_s[0] - 0.05 * len(q)  # near-optimal under the exact score
        overlaps.append(len(set(p_ids.tolist()) & set(e_ids.tolist())) / 5)
    assert sum(overlaps) / len(overlaps) >= 0.6


def test_pruning_only_removes_candidates(clustered_corpus):
    x, doclens = clustered_corpus
    idx = _index(x, doclens)
    q = torch.nn.functional.normalize(torch.randn(8, 32, generator=torch.Generator().manual_seed(1)), dim=-1)
    s_cq = idx.codec.centroids @ q.T
    few = PlaidSearcher(idx, PlaidConfig(nprobe=1)).candidates(s_cq)
    many = PlaidSearcher(idx, PlaidConfig(nprobe=4)).candidates(s_cq)
    assert set(few.tolist()) <= set(many.tolist())
