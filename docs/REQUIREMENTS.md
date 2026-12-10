# colbert-rag: requirements

This document describes what colbert-rag does in version 0.1.0.

## Purpose

To implement ColBERT late-interaction retrieval, ColBERTv2 residual compression and PLAID-style
search from scratch, to compare them with simpler retrievers on BEIR SciFact, and to use the
result as the retriever in a small question-answering pipeline with citations.

## Users

- Someone learning how late-interaction retrieval works and who wants readable code.
- Someone who wants to reproduce the SciFact comparison on a laptop.

## Functional requirements

| ID | The program must | Where |
|---|---|---|
| F1 | download SciFact and the ColBERTv2 and MiniLM checkpoints | `scripts/download.sh` (`make data`) |
| F2 | encode queries and passages as ColBERT token vectors, using the published weights | `encoder.py` |
| F3 | score and rank every passage by exact MaxSim | `maxsim.py` |
| F4 | compress token vectors to a centroid id and a 1-bit or 2-bit residual | `compression.py`, `index.py` |
| F5 | search a compressed index in four PLAID stages | `plaid.py` |
| F6 | provide BM25 and single-vector baselines | `bm25.py`, `biencoder.py` |
| F7 | report nDCG@10, Recall@100, index size, latency and agreement with exact search | `evaluate.py`, `metrics.py` |
| F8 | answer a question from the retrieved passages with numbered citations | `rag.py` |
| F9 | fall back to quoting sentences, and say so, when no local language model answers | `rag.py` |
| F10 | demonstrate the in-batch-negatives training objective on SciFact | `train.py` |

The commands are `colbert-rag index`, `eval`, `search`, `ask` and `finetune`.

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | No `colbert-ai`, RAGatouille or FAISS | dependencies in `pyproject.toml` |
| N2 | With lossless compression and no pruning, PLAID matches exact search | `tests/test_plaid.py` |
| N3 | Compression error stays within the stated bound and falls as bits increase | `tests/test_compression.py` |
| N4 | CI needs no model or dataset download | tests marked `needs_model` and `needs_data` are excluded |
| N5 | Reported results come from files the code writes | `results/scifact.md` and `results/scifact.json` |

## Environment

Python 3.12 or later, installed through `uv`. Encoding uses Apple MPS when available and the CPU
otherwise; search always runs on the CPU. `make ask` can use a local Ollama server, but does not
require one.

## Out of scope

- Training ColBERTv2 from scratch.
- Saving or evaluating fine-tuned weights.
- Large-corpus indexing: sharding, memory mapping and incremental updates.
- Datasets other than SciFact from the command line.
