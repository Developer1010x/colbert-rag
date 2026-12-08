import torch

from colbert_rag.maxsim import ExactSearcher, l2_normalize, maxsim, maxsim_batch, pad_ragged

from .conftest import unit


def test_l2_normalize_unit_rows_and_zero_safe():
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    y = l2_normalize(x)
    assert torch.allclose(y[0], torch.tensor([0.6, 0.8]))
    assert torch.all(torch.isfinite(y))
    z = l2_normalize(torch.randn(50, 128))
    assert torch.allclose(z.norm(dim=-1), torch.ones(50), atol=1e-6)


def test_maxsim_hand_computed():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[0.6, 0.8], [1.0, 0.0]])
    # token 1 best match: 1.0 (d2); token 2 best match: 0.8 (d1)
    assert abs(maxsim(q, d).item() - 1.8) < 1e-6


def test_maxsim_matches_naive_loops():
    q, d = unit(7, 16, seed=1), unit(11, 16, seed=2)
    naive = sum(max(float(q[i] @ d[j]) for j in range(11)) for i in range(7))
    assert abs(maxsim(q, d).item() - naive) < 1e-5


def test_maxsim_bounds_and_self_score():
    q = unit(8, 16, seed=3)
    assert abs(maxsim(q, q).item() - 8) < 1e-5  # every token matches itself
    d = unit(20, 16, seed=4)
    assert -8 <= maxsim(q, d).item() <= 8


def test_maxsim_invariant_to_doc_token_order_and_duplicates():
    q, d = unit(5, 16, seed=5), unit(9, 16, seed=6)
    perm = torch.randperm(9)
    assert torch.allclose(maxsim(q, d), maxsim(q, d[perm]))
    assert torch.allclose(maxsim(q, d), maxsim(q, torch.cat([d, d[:3]])))


def test_batch_ignores_padding():
    q = unit(4, 8, seed=7)
    docs = [unit(n, 8, seed=10 + n) for n in (3, 6, 1)]
    padded, mask = pad_ragged(torch.cat(docs), [3, 6, 1])
    padded[~mask] = 10.0  # garbage in the padding must not leak into the score
    got = maxsim_batch(q, padded, mask)
    want = torch.stack([maxsim(q, d) for d in docs])
    assert torch.allclose(got, want, atol=1e-5)


def test_exact_search_ranks_by_maxsim():
    docs = [unit(n, 8, seed=20 + i) for i, n in enumerate([4, 7, 2, 9, 5])]
    q = docs[3][:3].clone()  # query made of doc 3's tokens -> doc 3 must win with score 3
    padded, mask = pad_ragged(torch.cat(docs), [len(d) for d in docs])
    idx, scores = ExactSearcher(padded, mask, chunk=2).search(q, k=5)
    assert idx[0].item() == 3 and abs(scores[0].item() - 3.0) < 1e-5
    assert torch.all(scores[:-1] >= scores[1:])
