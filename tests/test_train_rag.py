import torch

from colbert_rag.rag import split_sentences
from colbert_rag.train import inbatch_loss, inbatch_scores

from .conftest import unit


def test_inbatch_scores_diagonal_is_maxsim():
    from colbert_rag.maxsim import maxsim

    Q, D = unit(3, 4, 8, seed=1), unit(3, 6, 8, seed=2)
    mask = torch.ones(3, 6, dtype=torch.bool)
    mask[1, 4:] = False
    s = inbatch_scores(Q, D, mask)
    assert s.shape == (3, 3)
    assert torch.allclose(s[0, 1], maxsim(Q[0], D[1, :4]), atol=1e-5)
    assert torch.allclose(s[2, 2], maxsim(Q[2], D[2]), atol=1e-5)


def test_inbatch_loss_rewards_matching_pairs():
    D = unit(4, 6, 8, seed=3)
    mask = torch.ones(4, 6, dtype=torch.bool)
    aligned = inbatch_loss(D[:, :3].clone(), D, mask)  # each query = its own doc's tokens
    shuffled = inbatch_loss(D[[1, 2, 3, 0], :3].clone(), D, mask)
    assert aligned < shuffled


def test_inbatch_loss_gradient_flows():
    Q = unit(2, 3, 8, seed=4).requires_grad_()
    loss = inbatch_loss(Q, unit(2, 5, 8, seed=5), torch.ones(2, 5, dtype=torch.bool))
    loss.backward()
    assert Q.grad is not None and torch.isfinite(Q.grad).all()


def test_split_sentences():
    s = split_sentences("Vitamin C prevents scurvy in sailors. It was shown in 1747 by Lind. Ok.")
    assert s == ["Vitamin C prevents scurvy in sailors.", "It was shown in 1747 by Lind."]
