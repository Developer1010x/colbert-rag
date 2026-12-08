"""BEIR-format dataset loading (corpus.jsonl, queries.jsonl, qrels/<split>.tsv)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BeirDataset:
    doc_ids: list[str]
    titles: list[str]
    texts: list[str]
    queries: dict[str, str]  # only the queries that have qrels in the split
    qrels: dict[str, dict[str, int]]

    def doc_strings(self) -> list[str]:
        """Text that gets indexed: title and abstract joined by a space (empty titles are skipped)."""
        return [f"{t} {x}".strip() for t, x in zip(self.titles, self.texts, strict=True)]


def load_beir(root: str | Path, split: str = "test") -> BeirDataset:
    root = Path(root)
    doc_ids, titles, texts = [], [], []
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            titles.append(d.get("title", "") or "")
            texts.append(d.get("text", "") or "")
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header: query-id corpus-id score
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]
    return BeirDataset(doc_ids, titles, texts, queries, qrels)
