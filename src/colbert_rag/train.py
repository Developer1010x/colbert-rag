"""ColBERT training objective with in-batch negatives (a short demonstration fine-tune).

For a batch of B (query, positive passage) pairs, every other passage in the batch acts as a
negative. Scores S[i, j] = MaxSim(q_i, d_j) form a B x B matrix and the loss is the cross-entropy
of each row against the diagonal:  L = -1/B sum_i log softmax(S[i, :])[i].
(The original ColBERT paper trains with a pairwise softmax over (q, d+, d-) triples; ColBERTv2
adds in-batch negatives and distillation. Only the in-batch term is implemented here.)
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from .data import BeirDataset


def inbatch_scores(Q: torch.Tensor, D: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
    """Q (B, Lq, dim), D (B, Ld, dim), d_mask (B, Ld) -> (B, B) MaxSim matrix [query, doc]."""
    sim = torch.einsum("aqd,bld->ablq", Q, D)  # (Bq, Bd, Ld, Lq)
    sim = sim.masked_fill(~d_mask[None, :, :, None], float("-inf"))
    return sim.max(dim=2).values.sum(dim=-1)


def inbatch_loss(Q: torch.Tensor, D: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
    s = inbatch_scores(Q, D, d_mask)
    return F.cross_entropy(s, torch.arange(s.shape[0], device=s.device))


def training_pairs(ds: BeirDataset) -> list[tuple[str, str]]:
    pos = {d: i for i, d in enumerate(ds.doc_ids)}
    docs = ds.doc_strings()
    return [(ds.queries[q], docs[pos[d]]) for q, rels in ds.qrels.items() for d, r in rels.items() if r > 0]


def finetune_demo(
    model, train: BeirDataset, steps: int = 30, batch_size: int = 8, lr: float = 3e-6, seed: int = 0
):
    """Fine-tune for a few steps; returns (loss per step, held-out in-batch loss before, after)."""
    rng = random.Random(seed)
    pairs = training_pairs(train)
    rng.shuffle(pairs)
    held, pairs = pairs[: batch_size * 4], pairs[batch_size * 4 :]

    def batch_loss(batch):
        Q = model.query_forward([b[0] for b in batch])
        D, m = model.doc_forward([b[1] for b in batch])
        return inbatch_loss(Q, D, m)

    def held_loss():
        model.eval()
        with torch.no_grad():
            vals = [batch_loss(held[i : i + batch_size]).item() for i in range(0, len(held), batch_size)]
        return sum(vals) / len(vals)

    before = held_loss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.train()
    for step in range(steps):
        batch = [pairs[(step * batch_size + j) % len(pairs)] for j in range(batch_size)]
        loss = batch_loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    after = held_loss()
    return losses, before, after
