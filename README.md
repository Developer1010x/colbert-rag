# colbert-rag

[![ci](https://github.com/Developer1010x/colbert-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/colbert-rag/actions/workflows/ci.yml)

A from-scratch implementation of **ColBERT late-interaction retrieval**, **ColBERTv2 residual
compression** and a **PLAID-style centroid-pruned search engine**, evaluated on BEIR SciFact
against BM25 and a single-vector bi-encoder, and used as the retriever in a small
retrieval-augmented generation (RAG) pipeline that answers with citations.

No `colbert-ai` / RAGatouille / FAISS: the encoder module, MaxSim, k-means, the residual codec,
bit packing, inverted lists, the four PLAID stages, BM25 and the metrics are all written here in
PyTorch and NumPy. Pretrained **weights** come from the public
[`colbert-ir/colbertv2.0`](https://huggingface.co/colbert-ir/colbertv2.0) checkpoint (MIT
licence), loaded into this repository's own model code.

> New to late interaction? [EXPLAINED.md](EXPLAINED.md) walks through the maths, the design and
> the code, and ends with ten interview questions and answers.

## Papers

| Paper | What is used here |
|---|---|
| O. Khattab, M. Zaharia. *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.* SIGIR 2020. [arXiv:2004.12832](https://arxiv.org/abs/2004.12832) | token encoder, `[Q]`/`[D]` markers, `[MASK]` query augmentation, MaxSim, exact search |
| K. Santhanam, O. Khattab, J. Saad-Falcon, C. Potts, M. Zaharia. *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction.* NAACL 2022. [arXiv:2112.01488](https://arxiv.org/abs/2112.01488) | centroid + 1/2-bit residual compression, checkpoint weights |
| K. Santhanam, O. Khattab, C. Potts, M. Zaharia. *PLAID: An Efficient Engine for Late Interaction Retrieval.* CIKM 2022. [arXiv:2205.09707](https://arxiv.org/abs/2205.09707) | 4-stage centroid interaction / pruning search, Table 2 hyperparameters |
| N. Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets & Benchmarks. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663) | SciFact data, reference BM25 / ColBERT numbers |

## Implemented vs not implemented

| Implemented | Not implemented (deliberately) |
|---|---|
| ColBERT encoder module (BERT-base + bias-free 768→128 projection, L2 norm), `[Q]`=`[unused0]`, `[D]`=`[unused1]`, fixed 32-token queries padded with `[MASK]`, punctuation-masked documents | Training ColBERTv2 from scratch (hard-negative mining, cross-encoder distillation): the published weights are used |
| MaxSim (single and padded-batch), brute-force exact search | Custom C++/CUDA padding-free kernels from PLAID §4.5 (pure PyTorch gathers here) |
| Spherical k-means, `K = 2^floor(log2(16·√N))` centroids | Multi-process / chunked indexing to disk, memory-mapping, sharding |
| Residual codec: global quantile buckets, 1/2/4-bit packing, decompression, error bound | Product quantisation or other codec comparisons |
| PLAID stages 1–4 (inverted lists, centroid pruning `t_cs`, `ndocs`, `ndocs/4`, decompress + MaxSim) | Batched multi-query search; the PLAID "padding-free" layout |
| In-batch-negatives loss + 30-step fine-tune demo | Saving or evaluating fine-tuned weights |
| Own BM25, MiniLM bi-encoder baseline, nDCG@10 / Recall@100 | Stemming in BM25 (the BEIR reference uses Elasticsearch's English analyser) |
| RAG: PLAID retrieval → Ollama answer with citations, or an extractive fallback scored with MaxSim | Generative answers on this machine (see Limitations) |

## Architecture

```
                         offline (make index)                                     online (make ask / search)
  SciFact corpus ──► ColBERT doc encoder ──► token embeddings (fp16) ─┬─► ExactSearcher (baseline)
  5,183 abstracts    [CLS][D] ... [SEP]      ~1M × 128, L2-normalised  │
                     768→128, norm,                                     └─► k-means (K centroids)
                     drop punctuation                                        │
                                                                             ▼
                                                     residual codec: centroid id (int32) + b-bit residual
                                                     inverted lists: centroid → passage ids
                                                                             │
  question ──► ColBERT query encoder ──► Q (32 × 128) ─────────────────────► PLAID
               [CLS][Q] ... [SEP][MASK]…                                      1. top-nprobe centroids per query token → candidates
                                                                              2. centroid MaxSim with pruning (t_cs) → ndocs
                                                                              3. centroid MaxSim, no pruning → ndocs/4
                                                                              4. decompress residuals → exact MaxSim → top-k
                                                                                     │
                                                                                     ▼
                                                     RAG: Ollama (if a working model answers) ─► answer [1][2]
                                                          else extractive: split passages into sentences,
                                                          rank sentences by MaxSim, quote with citations
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and `curl`. Python 3.12 is installed by uv.

```bash
make setup    # uv sync (locked dependencies)
make data     # curl: SciFact (2.8 MB) + colbertv2.0 (438 MB) + all-MiniLM-L6-v2 (91 MB)
make index    # encode SciFact, build 2-bit and 1-bit PLAID indexes into indexes/
make eval     # all retrievers on SciFact test -> results/scifact.{json,md}
make test     # unit tests (+ model tests if the checkpoint is downloaded)
make lint     # ruff check + format check

make search Q="Does vitamin D supplementation reduce the risk of fractures?"
make ask    Q="Does vitamin D supplementation reduce the risk of fractures?"
make finetune # 30-step in-batch-negatives fine-tune demo
```

## Results: BEIR SciFact (test, 300 queries, 5,183 abstracts)

Every number below is copied from `results/scifact.md`, written by `make eval` (full JSON in
`results/scifact.json`). Documents are indexed as `title + " " + abstract`, truncated to 300
tokens for ColBERT (the BEIR setting from the ColBERTv2 paper, Appendix F).

| Method | nDCG@10 | Recall@100 | Index size (MB) | Search p50 (ms) | Search p95 (ms) | Query encode (ms) |
|---|---|---|---|---|---|---|
| BM25 (ours) | 0.6693 | 0.8859 | 4.06 | 0.31 | 0.6 | - |
| MiniLM-L6 bi-encoder | 0.6451 | 0.9250 | 7.59 | 0.16 | 0.97 | 2.53 |
| ColBERTv2 exact (fp16) | **0.6917** | 0.9253 | 298.19 | 229.16 | 457.66 | 10.93 |
| ColBERTv2 PLAID 2-bit | 0.6894 | **0.9260** | 52.49 | 139.82 | 166.38 | 10.93 |
| ColBERTv2 PLAID 1-bit | 0.6873 | 0.9220 | 33.86 | 131.95 | 166.06 | 10.93 |

| Codec | bytes/vector | vs fp16 | mean cosine(original, decompressed) | 1st-percentile cosine | centroids |
|---|---|---|---|---|---|
| 2-bit | 36 | 7.11× | 0.9804 | 0.8842 | 16,384 |
| 1-bit | 20 | 12.8× | 0.9558 | 0.8083 | 16,384 |

PLAID agreement with exact search (mean top-10 overlap over the 300 queries): **0.907** at 2 bits,
**0.841** at 1 bit. PLAID settings: `nprobe=2, t_cs=0.45, ndocs=1024` (PLAID Table 2, k=100).

**Hardware / timing context.** Apple M4 (arm64), macOS, PyTorch 2.15 — **Low Power Mode on**
for every timing in this README. Encoding runs on MPS; all search latencies are single-query,
single-process CPU wall-clock for the search step only (query encoding is the separate column).
Index build: corpus encoding 670 s (1,221,388 token vectors), one shared k-means run 199 s
(16,384 centroids), compression 15 s per bit width. "Index size" is what search holds in memory:
fp16 token matrix for exact; int32 centroid ids + packed residuals + fp32 centroids (8 MB) +
inverted lists for PLAID; float32 vectors for MiniLM; postings for BM25.

### Comparison with published SciFact numbers

| System | nDCG@10 (paper) | nDCG@10 (here) | Recall@100 (paper) | Recall@100 (here) | Source |
|---|---|---|---|---|---|
| BM25 | 0.665 | 0.6693 (own BM25) | 0.908 | 0.8859 | BEIR Table 2 / Table 9 |
| ColBERT (v1) | 0.671 | — | 0.878 | — | BEIR Table 2 / Table 9 |
| ColBERTv2 | 0.693 | 0.6917 exact, 0.6894 PLAID 2-bit | not reported | 0.9253 | ColBERTv2 Table 5(a) |

* **ColBERTv2 reproduces**: 0.6917 vs the reported 0.693 (a 0.0013 gap), using the published
  weights in this repo's own encoder and search code. The ColBERTv2 paper reports BEIR in nDCG@10
  only; the PLAID paper has no SciFact numbers.
* **BM25** is close on nDCG@10 but 2.2 points lower on Recall@100; the BEIR baseline uses
  Elasticsearch with stemming, this one has no stemmer and a short stop-word list.
* **all-MiniLM-L6-v2** has the best Recall@100 among the baselines but the lowest nDCG@10:
  single vectors find the neighbourhood but rank the top less precisely.
* **Document length matters**: the first run used the checkpoint's MS MARCO default of 180
  tokens and got ColBERT exact nDCG@10 **0.6464** / Recall@100 **0.8942**, no better than BM25
  (`results/scifact_doclen180.md`; its latency columns predate the decompression optimisation
  below and are not comparable). SciFact abstracts are long and the evidence is often late in the
  abstract; re-indexing at 300 tokens, as the paper does for BEIR, gave +4.5 nDCG points.

### What the latency numbers do and do not show

* PLAID 2-bit is 1.6× faster than brute-force exact MaxSim at p50 (139.8 vs 229.2 ms) while
  using 5.7× less memory, and loses 0.0023 nDCG@10. On a 5k-document corpus brute force is still
  feasible; PLAID's advantage grows with corpus size because stages 1–3 only touch int32
  centroid ids.
* Ad hoc per-stage profiling of the first (180-token) index showed residual **decompression**
  dominating PLAID at ~141 ms/query when bits were unpacked individually. Replacing that with a
  256-entry byte → bucket-weights lookup table (`ResidualCodec.byte_lut`) cut it to ~27 ms.
* **Latency is noisy on this laptop.** The same `make eval` code, run twice on the same index,
  gave PLAID 2-bit p50 = 94.3 ms in one run and 139.8 ms in the next (exact: 269.9 vs 229.2 ms);
  a separate alternating benchmark gave 2-bit 138.8 / 138.3 ms and 1-bit 132.9 / 135.5 ms. Treat
  differences under ~1.5× as noise. Robust conclusions: PLAID is faster than exact and 1-bit is
  marginally faster than 2-bit, both are far slower than BM25 and a single-vector index at this
  corpus size, and the memory figures, which are deterministic.
* BM25 and MiniLM search in well under a millisecond here because the corpus is tiny; their
  cost is a sparse lookup or a 5,183 × 384 matrix–vector product.

## RAG demo

```
$ make ask Q="Does vitamin D supplementation reduce the risk of fractures?"
*** EXTRACTIVE FALLBACK: No working local LLM: answer is extracted verbatim from the retrieved passages. ***

Answer: INTRODUCTION Low vitamin D (VD) is associated with secondary hyperparathyroidism and both
contribute to deleterious consequences (reduced bone mineral density (BMD), risk of fractures and
falls). [2] CONTEXT Alendronate sodium reduces fracture risk in postmenopausal women who have
vertebral fractures, ... [1] The compliance to VD supplementation is lower in subjects without
osteoporosis or fragility fractures. [2]

Sources:
  [1] doc 11246427 (score 21.75): Effect of alendronate on risk of fracture in women with low bone density ...
  [2] doc 9555784 (score 19.58): Vitamin d deficiency in postmenopausal women - biological correlates.
  [3] doc 4462079 (score 19.54): Estimation of optimal serum concentrations of 25-hydroxyvitamin D ...
  ...
```

The pipeline first tries a local Ollama server (`/api/tags`, then `/api/generate` on each
installed model) and uses the first model that returns text. On the development machine no
Ollama server was reachable, so the **extractive fallback** ran and said so in its output: the
top-5 PLAID passages are split into sentences, each sentence is scored against the question with
ColBERT MaxSim, and the best three are quoted verbatim with `[n]` citations. As the example
shows, the fallback finds topical sentences but does not *answer* (it cannot say "yes/no"), and
the top-ranked passage is about alendronate rather than vitamin D: retrieval quality, not the
answerer, is the ceiling here.

## Training objective demo

`make finetune` runs 30 steps of in-batch-negatives training (batch 8, AdamW, lr 3e-6) on
SciFact's *training* qrels, starting from the ColBERTv2 weights:

```
train loss, mean of first 5 steps: 0.2700; mean of last 5 steps: 0.2011
held-out in-batch loss: before 0.0457 -> after 0.0352 (weights are not saved)
```

It took 218 s wall-clock on MPS (Low Power Mode on). This shows the loss and gradients are
wired correctly; it is not evidence of a better retriever (the weights are neither saved nor
evaluated on the test set, and 30 steps is far too few to matter).

## Design decisions & trade-offs

* **Own model code, published weights.** Training ColBERTv2 needs MS MARCO hard negatives and a
  cross-encoder teacher; that would be weeks of GPU time and is not the point. Loading the MIT
  checkpoint into a short module keeps every architectural detail (markers, `[MASK]`
  augmentation, punctuation masking, projection) explicit and testable, and the near-exact match
  with the paper's 0.693 is evidence that those details are right.
* **Padded tensors instead of custom kernels.** Batched MaxSim and centroid interaction use
  padded `(N, L, ·)` tensors and `torch` gathers. PLAID's padding-free C++ kernels would be faster,
  but the padded version is readable, testable against a naive loop, and fast enough for 5k docs.
* **Search on CPU, encoding on MPS.** Latency numbers are reproducible on any machine without a
  GPU and are not distorted by asynchronous MPS kernels; encoding is where the GPU helps most.
* **int32 centroid ids (4 bytes)** as in the paper, although 2 bytes would suffice for ≤ 65,536
  centroids: it keeps the bytes-per-vector figures directly comparable with Sec. 3.3 (20 / 36 B).
* **Global quantile buckets** (one set of cut-offs for all dimensions) follow the reference
  design. Per-dimension buckets would lower error slightly at the cost of 128× more codec state.
* **One k-means run shared by all bit widths**, so 1-bit and 2-bit indexes differ only in the
  residual codec and the comparison isolates the effect of the bits.
* **Exact search is the correctness oracle.** Tests require PLAID with a lossless codec and no
  pruning to reproduce brute-force rankings and scores exactly, so any later optimisation of the
  fast path is checked against the slow, obviously-correct one.
* **Extractive fallback instead of a bigger model.** The project does not download a
  language model; a fallback that clearly announces itself is more honest than a silently degraded
  answer.

## Reproducing the results

Hardware used: Apple M4, macOS (Darwin 25.6), 24 GB RAM, **Low Power Mode on**, PyTorch 2.15.0
(MPS for encoding, CPU for search), Python 3.12 via uv 0.12.

```bash
git clone https://github.com/Developer1010x/colbert-rag && cd colbert-rag
make setup              # uv sync --locked environment (uv.lock is committed)
make data               # SciFact zip (sha256 536e1444...0165) + two checkpoints via curl
make index              # ≈ 15 min here: encode (670 s) + k-means (199 s) + compress
make eval               # 304 s here; writes results/scifact.{json,md}
make test               # 37 tests (4 need the checkpoint)
```

* Without Apple silicon everything runs on CPU (`uv run colbert-rag --cpu index`); expect slower
  encoding, identical retrieval metrics up to floating-point noise.
* Metrics should match to ~3 decimal places; latencies depend on hardware and power settings.
* To reproduce the 180-token ablation: `uv run colbert-rag index --doc-maxlen 180 && make eval`.

## Tests and CI

`make test` runs the whole suite: MaxSim maths against hand-computed values and naive loops,
normalisation, padding masks, bit packing, k-means, the compression round-trip **error bound**,
"more bits → lower error", the paper's byte layout, the lookup-table decoder against plain bit
unpacking, inverted-list correctness, **PLAID == exact search with a lossless codec**, PLAID
consistency with exact search under real pruning, the metrics (hand-computed nDCG/recall), BM25,
the in-batch loss, and sentence splitting.

Tests that need downloads are marked and **excluded in CI**: `needs_model` (the 4 tests in
`tests/test_encoder.py` that load the ColBERTv2 checkpoint) and `needs_data`. CI
(`.github/workflows/ci.yml`, `ubuntu-latest`) installs the locked environment with **CPU-only
PyTorch** wheels from the PyTorch index (configured in `pyproject.toml`, Linux only) and runs
`make lint` and `make test-ci` (`pytest -m "not needs_model and not needs_data"`), so every
maths, compression, PLAID and metrics test runs on synthetic vectors without network access to
model hubs.

## Limitations

* **One small dataset.** SciFact has 5,183 documents and 300 queries; results on one BEIR task
  do not establish general quality, and PLAID's speed-ups are modest at this scale.
* **Latency is laptop-grade.** Single run, Low Power Mode, no warm-up control beyond the first
  query, no batching. Don't read small latency differences as real.
* **Padded PyTorch, not PLAID's kernels.** Stage 2/3 materialise `(n, L, 32)` tensors; on large
  corpora the padding-free C++ kernels in the paper matter.
* **No index persistence beyond `torch.save`.** No memory-mapping, sharding or incremental updates.
* **BM25 is simplified** (no stemming), so it is a reasonable but not reference-exact baseline.
* **The answerer is extractive** on this machine; with a working Ollama model the code path
  for generation exists but was not exercised here.
* **The fine-tune is a demonstration** of the objective on SciFact's training queries, not a
  training recipe: weights are not saved and not evaluated.
* SciFact is licensed **CC BY-NC 2.0** (per BEIR); it is downloaded at run time, not redistributed.

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Licence

MIT — see [LICENSE](LICENSE). Checkpoints are downloaded at run time: `colbert-ir/colbertv2.0`
(MIT) and `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).
