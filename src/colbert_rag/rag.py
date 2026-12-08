"""Retrieval-augmented answering: PLAID retrieval -> answer with numbered citations.

Generation uses a local Ollama server if one is reachable *and* actually produces text; otherwise
it falls back to an extractive answer: the retrieved passages are split into sentences, each
sentence is scored against the query with ColBERT MaxSim, and the best sentences are returned
verbatim with their source citation. The fallback is announced explicitly in the output.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import torch

from .maxsim import maxsim_batch

OLLAMA_URL = "http://localhost:11434"
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


@dataclass
class Answer:
    text: str
    mode: str  # "ollama:<model>" or "extractive-fallback"
    sources: list[dict] = field(default_factory=list)
    note: str = ""


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 20]


def _ollama(prompt: str, timeout: float = 60.0) -> tuple[str, str] | None:
    """Return (model, text) from the first local Ollama model that answers, else None."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as r:
            models = [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return None
    for model in models:
        body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = json.load(r).get("response", "").strip()
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if text:
            return model, text
    return None


class RAG:
    def __init__(self, colbert, searcher, doc_ids: list[str], titles: list[str], texts: list[str]):
        self.colbert, self.searcher = colbert, searcher
        self.doc_ids, self.titles, self.texts = doc_ids, titles, texts

    def retrieve(self, question: str, k: int = 5) -> list[dict]:
        q = self.colbert.encode_queries([question])[0]
        pids, scores = self.searcher.search(q, k)
        return [
            {"n": i + 1, "pid": int(p), "doc_id": self.doc_ids[p], "title": self.titles[p], "score": float(s)}
            for i, (p, s) in enumerate(zip(pids.tolist(), scores.tolist(), strict=True))
        ]

    def extractive(self, question: str, sources: list[dict], n_sentences: int = 3) -> str:
        cands = [(s["n"], sent) for s in sources for sent in split_sentences(self.texts[s["pid"]])]
        if not cands:
            return "No supporting sentence found in the retrieved passages."
        q = self.colbert.encode_queries([question])[0]
        with torch.inference_mode():
            emb, keep = self.colbert.doc_forward([c[1] for c in cands])
        scores = maxsim_batch(q, emb.float().cpu(), keep.cpu())
        best = torch.topk(scores, min(n_sentences, len(cands))).indices.tolist()
        return " ".join(f"{cands[i][1]} [{cands[i][0]}]" for i in best)

    def answer(self, question: str, k: int = 5, use_llm: bool = True) -> Answer:
        sources = self.retrieve(question, k)
        if use_llm:
            context = "\n\n".join(f"[{s['n']}] {s['title']}\n{self.texts[s['pid']]}" for s in sources)
            prompt = (
                "Answer the question using only the numbered sources. Cite sources like [1]. "
                "If the sources do not contain the answer, say so.\n\n"
                f"Sources:\n{context}\n\nQuestion: {question}\nAnswer:"
            )
            got = _ollama(prompt)
            if got:
                return Answer(got[1], f"ollama:{got[0]}", sources)
        return Answer(
            self.extractive(question, sources),
            "extractive-fallback",
            sources,
            note="No working local LLM: answer is extracted verbatim from the retrieved passages.",
        )
