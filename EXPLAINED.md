# ColBERT, ColBERTv2 and PLAID, explained

This document teaches the ideas behind the code in this repository, from first principles,
and points to the file that implements each one. Numbers quoted here come from
`results/scifact.md` (produced by `make eval`); everything else is maths or design.

---

## 1. Single-vector retrieval vs late interaction

**Single-vector (bi-encoder) retrieval.** A model such as all-MiniLM-L6-v2 turns a whole query
into one vector `q` and each document into one vector `d`. Relevance is `cos(q, d)`. Documents
are encoded offline, so a query costs one encoder pass plus a nearest-neighbour search. The
weakness: an entire passage, which may discuss five things, is squeezed into one 384-d point.
Fine-grained matches ("*which* protein, in *which* cell type?") get averaged away.

**Cross-encoder.** Concatenate query and document and run BERT over both. Every query token
attends to every document token, which is very accurate, but nothing can be precomputed: you
must run BERT once per (query, document) pair, so it is only usable for reranking a short list.

**Late interaction (ColBERT).** Keep *one vector per token* on both sides, encode documents
offline (like a bi-encoder), and delay the interaction to a cheap, non-learned operator at
search time: MaxSim. You get token-level matching (like a cross-encoder, though much weaker
than full attention) with document-side precomputation (like a bi-encoder).

```
bi-encoder:        q ──BERT──► [q]          d ──BERT──► [d]           score = q·d
cross-encoder:     [q ; d] ──BERT──► score                            (no precomputation)
late interaction:  q ──BERT──► [q1..q32]    d ──BERT──► [d1..dm]      score = Σ_i max_j qi·dj
```

## 2. The MaxSim operator

With L2-normalised token embeddings `E_q ∈ R^{|q|×128}` and `E_d ∈ R^{|d|×128}`:

```
S(q, d) = Σ_{i=1..|q|}  max_{j=1..|d|}  E_q[i] · E_d[j]
```

Read it as: *every query token looks for its best evidence in the document, and the document's
score is the sum of that evidence*. Properties (each is a test in `tests/test_maxsim.py`):

* Because rows are unit vectors, each dot product is a cosine in `[-1, 1]`, so
  `-|q| ≤ S ≤ |q|`, and `S(q, q) = |q|`.
* It is invariant to the order of document tokens, and duplicating a document token changes
  nothing (max is idempotent). Late interaction is a "bag of contextualised embeddings".
* Batched over padded documents, padding must be masked to `-inf` before the max, otherwise
  garbage padding vectors could win (`maxsim_batch` in `src/colbert_rag/maxsim.py`).
* Cost of one score: `|q|·|d|·128` multiply-adds, i.e. up to 32 × 300 × 128 ≈ 1.2 M for a SciFact abstract.

## 3. Why it is more expressive, yet still indexable

*More expressive*: a single vector must represent all aspects of a passage at once. With
MaxSim, the query token "fracture" can match a passage token about fractures while "vitamin"
matches a different token elsewhere; the passage never has to be summarised into one point.

*Indexable*: the document side is independent of the query, so `E_d` is computed once offline.
And `max_j E_q[i]·E_d[j]` is a nearest-neighbour problem per query token: a passage can only
score highly if some of its tokens are near some query token. That is what makes
approximate search possible: find, for each query token, the document tokens near it (via an
ANN index or, in ColBERTv2/PLAID, via cluster centroids), take the union of their passages as
candidates, and score only those exactly.

## 4. The encoder and query augmentation

`src/colbert_rag/encoder.py`:

```
query:    [CLS] [Q] what causes scurvy ? [SEP] [MASK] [MASK] ... [MASK]     (always 32 tokens)
document: [CLS] [D] scurvy is a disease resulting from ... [SEP]           (≤ 300 tokens on BEIR)
E = normalise( W · BERT(tokens) )       W: 768 → 128, no bias
```

* `[Q]`/`[D]` are the otherwise unused vocabulary entries `[unused0]`/`[unused1]`; they let one
  shared BERT know which side it is encoding.
* Document punctuation tokens are dropped after encoding (they rarely carry meaning, and
  dropping them shrinks the index).
* **Query augmentation**: short queries are padded with `[MASK]` rather than `[PAD]`, and those
  `[MASK]` outputs are kept as real query vectors. Each one is a learned, contextualised
  "soft expansion term": BERT tends to place them near words that *could* appear with the query.
  The ColBERT paper's ablation (§4.4, Figure 5, MS MARCO dev) shows a
  noticeable MRR@10 drop without it. With this checkpoint the `[MASK]` positions are not
  attended *to* (attention mask 0, matching `attend_to_mask_tokens=False`), but they still
  attend to the real tokens and produce output vectors that take part in MaxSim.
* Weights: initialised from the public `colbert-ir/colbertv2.0` checkpoint (MIT licence), loaded
  into this repo's own `nn.Module`. The BERT pooler weights in that file are unused.

**Training objective** (`src/colbert_rag/train.py`). For B (query, positive) pairs, build the
B×B matrix `S[i, j] = MaxSim(q_i, d_j)`; every off-diagonal document is a negative "for free".
Loss = cross-entropy of each row against its diagonal. `make finetune` runs 30 steps on SciFact's
training qrels to show the objective trains; it does not save the weights.

## 5. ColBERTv2 residual compression

Storing every token vector in fp16 costs `128 × 2 = 256` bytes; SciFact at 300 tokens needs about 1.2 million
of them. ColBERTv2's observation: token embeddings cluster tightly (around the meaning of a word
in context), so a vector is well described by *which cluster it is in* plus a *small correction*.

```
k-means on a sample of token vectors  →  centroids C_1..C_K      K = 2^floor(log2(16·sqrt(N)))
for each vector v:
    t  = argmax_k  C_k · v                    (nearest centroid; stored as int32 = 4 bytes)
    r  = v − C_t                              (residual, small)
    r~ = quantise(r) at b bits per dimension  (128·b/8 bytes)
decompress:  v~ = normalise(C_t + r~)
```

**Quantiser** (`src/colbert_rag/compression.py`). Residual values from a held-out sample are
pooled across all dimensions. With `b` bits there are `2^b` buckets; the `2^b − 1` cut-offs are
the quantiles `i / 2^b`, so each bucket is equally populated, and each bucket's
reconstruction value ("bucket weight") is the quantile at its midpoint `(i + ½) / 2^b`.

* 1 bit: buckets "below the median" / "above the median", decoded as the 25th / 75th percentile.
* 2 bits: four buckets, decoded at the 12.5 / 37.5 / 62.5 / 87.5th percentiles.

**Error bound** (tested in `tests/test_compression.py`): a value and its decoded weight lie in the
same bucket `[e_i, e_{i+1}]`, so `|r_d − r~_d| ≤ max_i (e_{i+1} − e_i)` for values inside the
fitted range. More bits → narrower buckets → smaller error.

**Storage**: `4 + 16·b` bytes per vector: 20 bytes at 1 bit (12.8× smaller than fp16), 36 bytes
at 2 bits (7.1×), exactly the layout in Sec. 3.3 of the ColBERTv2 paper. (Using a 2-byte centroid
id would be enough for ≤ 65,536 centroids; this repo keeps the paper's 4 bytes.)

**Why it works**: the centroid alone already captures most of the direction (mean cosine with the
original is typically high); the residual bits push each vector back towards its exact position
along each axis. `make eval` reports the measured cosine between original and decompressed
vectors for both bit widths.

## 6. PLAID: the search pipeline

Vanilla ColBERTv2 search finds candidate passages via centroids and then decompresses *all*
their vectors, which is slow. PLAID (`src/colbert_rag/plaid.py`) observes that centroid ids alone
are a good proxy for the vectors, and filters candidates in stages before any decompression:

```
          Q (32×128)
              │  S_cq = C · Qᵀ        (K × 32 matrix of centroid–query-token similarities)
Stage 1  ─────┤  for each query token take its top-nprobe centroids;
              │  candidates = ∪ inverted_list[centroid]          (centroid → passage ids)
Stage 2  ─────┤  centroid interaction WITH pruning: replace each doc token by its centroid's row of
              │  S_cq; drop tokens whose centroid has max_j S_cq[c, j] < t_cs; MaxSim → top ndocs
Stage 3  ─────┤  centroid interaction WITHOUT pruning on those → top ndocs/4
Stage 4  ─────┘  decompress residuals for the survivors only, exact MaxSim → top k
```

Stages 1–3 touch one `int32` per token and a precomputed K×32 score table: a gather plus
max/sum, no 128-d arithmetic. Only `ndocs/4` passages are ever decompressed. Defaults follow
PLAID Table 2 for k = 100: `nprobe = 2`, `t_cs = 0.45`, `ndocs = 1024`.

Correctness check (`tests/test_plaid.py`): if every vector is its own centroid (residual = 0)
and nothing is pruned, PLAID must return *exactly* the brute-force ranking and scores. With real
pruning and 2-bit residuals, the exact winner must survive and the top-k must overlap heavily.
A lesson from writing those tests: when token vectors are *not* tightly clustered (high noise
relative to the cluster structure), centroid interaction is a poor proxy and Stage 2 can prune
the true best passage. PLAID's speed relies on the clustering property of real ColBERT
embeddings.

## 7. Metrics

* **nDCG@10**: `DCG = Σ_{r=1..10} rel_r / log2(r + 1)`, normalised by the DCG of the ideal
  ordering. Rewards putting relevant documents near the top; 1.0 is perfect.
* **Recall@100**: fraction of a query's relevant documents found in the top 100. This measures a
  first-stage retriever's ceiling: a reranker or an LLM cannot use what was never retrieved.
* Both are averaged over SciFact's 300 test queries (`src/colbert_rag/metrics.py`; unit tests
  include hand-computed values).
* **Index size** (MB of what search needs in memory) and **latency** (median and p95 wall-clock
  per query of the search step on CPU; query encoding is reported separately).

## 8. File tour

| File | What it does |
|---|---|
| `src/colbert_rag/encoder.py` | ColBERT module: BERT + 768→128 projection, `[Q]`/`[D]` markers, `[MASK]` augmentation, punctuation mask, checkpoint loading |
| `src/colbert_rag/maxsim.py` | MaxSim, padded batch MaxSim, brute-force `ExactSearcher` |
| `src/colbert_rag/compression.py` | spherical k-means, residual codec (quantile buckets, bit packing), error bound |
| `src/colbert_rag/plaid.py` | compressed index, inverted lists, 4-stage PLAID search |
| `src/colbert_rag/index.py` | corpus encoding, building/saving/loading compressed indexes, reconstruction report |
| `src/colbert_rag/bm25.py` | Okapi BM25 over a numpy inverted index |
| `src/colbert_rag/biencoder.py` | all-MiniLM-L6-v2 mean-pooled single-vector baseline |
| `src/colbert_rag/metrics.py` | nDCG@k, Recall@k |
| `src/colbert_rag/evaluate.py` | runs all retrievers on SciFact, writes `results/scifact.{json,md}` |
| `src/colbert_rag/rag.py` | retrieve → answer with citations (Ollama or extractive fallback) |
| `src/colbert_rag/train.py` | in-batch-negatives loss and a short fine-tune demo |
| `src/colbert_rag/cli.py` | `colbert-rag index / eval / search / ask / finetune` |

## 9. Ten interview questions (with answers)

1. **Why not just use a cross-encoder?** It needs a full BERT pass per (query, document) pair,
   so cost grows linearly with the candidate count and nothing is precomputed. ColBERT encodes
   documents once offline and pays only MaxSim per candidate at query time.

2. **What does MaxSim compute, and what is its range for unit vectors?**
   `Σ_i max_j q_i·d_j`; each term is a cosine in [-1, 1], so the score lies in [-|q|, |q|].
   ColBERT queries are always 32 tokens, so scores are comparable across queries of different
   lengths.

3. **What is query augmentation and why does it help?** Padding queries to a fixed length with
   `[MASK]` tokens whose outputs are kept. They act as learned soft query-expansion terms and
   re-weight the real terms; the ablation in the original paper (§4.4, Figure 5) shows a quality drop without it.

4. **Why L2-normalise and project to 128 dimensions?** Normalisation makes every dot product a
   cosine, bounding each token's contribution. 128-d (from 768) cuts storage 6× with little
   quality loss, and the projection is learned end to end.

5. **How does ColBERTv2 compress the index, and how many bytes per vector?** Nearest centroid
   id (4 bytes) plus a 1- or 2-bit-per-dimension quantised residual (16 or 32 bytes): 20 or 36
   bytes versus 256 for fp16, i.e. 12.8× or 7.1× smaller.

6. **Why quantile-based buckets rather than uniform ones?** Residual values are concentrated
   near zero with long tails. Quantile cut-offs give each bucket equal population, which
   minimises error where the mass is; uniform buckets would waste codes on rare tail values.

7. **Explain PLAID's stages and which hyperparameter controls what.** Candidate generation
   (`nprobe` centroids per query token), centroid interaction with pruning (`t_cs`, keep `ndocs`),
   centroid interaction without pruning (keep `ndocs/4`), decompression + exact MaxSim (return
   `k`). Larger `nprobe`/`ndocs` and a lower `t_cs` raise recall and latency.

8. **Why can centroid interaction stand in for the real vectors?** Token embeddings cluster
   tightly, so `C_t · q ≈ v · q`. It fails when clusters are loose; the synthetic tests in this repo
   show Stage 2 dropping the true winner when noise dominates the cluster structure.

9. **Recall@100 or nDCG@10: which matters more for RAG?** Both, for different stages. Recall@k
   bounds what the generator can possibly see; nDCG@10 matters because only the top few passages
   fit in the prompt. A typical design is a high-recall first stage plus a precise reranker.

10. **How would you scale this to 100 M passages?** Shard the compressed index; keep centroids
    and the K × 32 score table in memory per shard; memory-map codes and residuals; batch
    queries; run stages 1–3 in a compiled (C++/Rust/GPU) kernel without padding as PLAID does;
    and tune `nprobe`/`ndocs` against a latency SLO using a held-out query set.
