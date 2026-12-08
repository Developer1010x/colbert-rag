"""Okapi BM25 over an in-memory inverted index (numpy only).

score(q, d) = sum_{t in q} idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))           (Lucene's non-negative variant)
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# A compact English stop-word list; no stemming (the BEIR BM25 baseline uses Elasticsearch's
# English analyser, which does stem, so small differences from the paper's BM25 are expected).
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have if in into is it its of on or such that the their
    then there these they this to was were which will with we our not no can than also""".split()  # noqa: SIM905
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        toks = [tokenize(d) for d in docs]
        self.n = len(docs)
        self.doclen = np.array([len(t) for t in toks], dtype=np.float32)
        self.avgdl = float(self.doclen.mean()) if self.n else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                postings.setdefault(term, []).append((i, tf))
        self.index = {
            term: (
                np.array([p[0] for p in pl], dtype=np.int32),
                np.array([p[1] for p in pl], dtype=np.float32),
            )
            for term, pl in postings.items()
        }
        self.idf = {
            term: math.log(1 + (self.n - len(pl) + 0.5) / (len(pl) + 0.5)) for term, pl in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doclen / self.avgdl)
        for term in tokenize(query):
            if term not in self.index:
                continue
            ids, tf = self.index[term]
            s[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[ids])
        return s

    def search(self, query: str, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(query)
        k = min(k, self.n)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return top, s[top]

    def nbytes(self) -> int:
        return sum(ids.nbytes + tf.nbytes for ids, tf in self.index.values()) + self.doclen.nbytes
