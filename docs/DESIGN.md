# colbert-rag: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## Data flow

```mermaid
flowchart TD
    C[SciFact passages] --> E[ColBERT document encoder]
    E --> T[(embeddings.pt, fp16)]
    T --> X[Exact MaxSim search]
    T --> K[k-means centroids]
    K --> R[Residual codec]
    R --> I[(plaid_1bit.pt and plaid_2bit.pt)]
    Q[Question] --> QE[ColBERT query encoder]
    QE --> X
    QE --> P[PLAID search]
    I --> P
    P --> A[Answer with citations]
```

## Modules (`src/colbert_rag/`)

| Module | Responsibility |
|---|---|
| `cli.py` | commands, paths and device selection |
| `data.py` | read a BEIR dataset |
| `encoder.py` | BERT plus a 768 to 128 projection, loaded from the ColBERTv2 checkpoint |
| `maxsim.py` | normalisation, MaxSim, padding and exact search |
| `compression.py` | spherical k-means, residual quantisation and bit packing |
| `index.py` | encode the corpus, build, save and load indexes |
| `plaid.py` | inverted lists and the four search stages |
| `bm25.py`, `biencoder.py` | baselines |
| `evaluate.py`, `metrics.py` | the comparison run and its measures |
| `rag.py` | retrieval and answering |
| `train.py` | in-batch loss and the short fine-tune |

## Encoding

- Queries are padded to 32 tokens with `[MASK]`. Every position is kept and takes part in MaxSim.
- Passages are truncated to 300 tokens by the `index` command (the checkpoint default is 180), and
  padding and punctuation vectors are dropped.
- All vectors are L2-normalised, so a dot product is a cosine similarity.

## Index

- The number of centroids is `2^floor(log2(16 * sqrt(N)))` for `N` token vectors.
- One k-means run is shared by the 1-bit and 2-bit indexes.
- Bucket cut-offs and weights are quantiles of the residuals of a held-out sample, shared by all
  dimensions.
- Each token takes 4 bytes for its centroid id, plus 16 bytes (1-bit) or 32 bytes (2-bit).
- Inverted lists map each centroid to the passages that contain it. They are rebuilt when an index
  is loaded.

## Search

1. For each query token, take its best `nprobe` centroids; their passages are the candidates.
2. Score candidates using centroid ids only, ignoring centroids below `t_cs`; keep `ndocs`.
3. Score the survivors again without pruning; keep the larger of `ndocs / 4` and `k`.
4. Decompress their residuals and rank them by MaxSim.

The defaults are `nprobe=2`, `t_cs=0.45` and `ndocs=1024`.

## Answering

`rag.py` asks each model on a local Ollama server in turn and uses the first non-empty reply. If
there is none, it splits the retrieved passages into sentences, scores each against the question
with MaxSim, and quotes the best three with their source numbers.

## Decisions and trade-offs

- Published weights with local model code: every encoder detail stays visible and testable.
- Padded tensors instead of C++ kernels: readable, but slower on large corpora.
- Search on the CPU: timings are not affected by asynchronous GPU kernels.
- Exact search is kept as the reference that PLAID is tested against.
