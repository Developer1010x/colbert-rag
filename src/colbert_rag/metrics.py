"""Retrieval metrics, matching the definitions used by BEIR / pytrec_eval."""

from __future__ import annotations

import math


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    """nDCG@k with graded gains rel and log2(rank+1) discount (rank starts at 1)."""
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int = 100) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def evaluate(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Mean nDCG@10 and Recall@100 over all queries in qrels (a missing run counts as 0)."""
    qids = list(qrels)
    ndcg = sum(ndcg_at_k(run.get(q, []), qrels[q], 10) for q in qids) / len(qids)
    rec = sum(recall_at_k(run.get(q, []), qrels[q], 100) for q in qids) / len(qids)
    return {"ndcg@10": ndcg, "recall@100": rec}
