import math

import pytest

from colbert_rag.bm25 import BM25, tokenize
from colbert_rag.metrics import evaluate, ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_zero():
    rels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rels) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], rels) == 0.0


def test_ndcg_hand_computed():
    # one relevant doc at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}) == pytest.approx(0.5)
    # graded: ideal order [2, 1]; ranking [1-doc, 2-doc]
    got = ndcg_at_k(["b", "a"], {"a": 2, "b": 1})
    want = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert got == pytest.approx(want)


def test_ndcg_cutoff():
    assert ndcg_at_k(["x"] * 10 + ["a"], {"a": 1}, k=10) == 0.0


def test_recall():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=100) == pytest.approx(2 / 3)


def test_evaluate_missing_query_counts_as_zero():
    out = evaluate({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}})
    assert out["ndcg@10"] == pytest.approx(0.5) and out["recall@100"] == pytest.approx(0.5)


def test_bm25_prefers_matching_and_rarer_terms():
    docs = ["the cat sat on the mat", "dogs chase cats", "quantum chromodynamics of gluons", "the cat"]
    bm = BM25(docs)
    assert bm.search("gluons", k=1)[0][0] == 2
    top, scores = bm.search("cat mat", k=4)
    assert top[0] == 0 and scores[0] > scores[1]
    assert tokenize("The Cat, the MAT!") == ["cat", "mat"]
