# BEIR SciFact (test): 5183 docs, 300 queries, 1221388 ColBERT token embeddings

Hardware: arm64 / Darwin 25.6.0, torch 2.15.0, encoding on mps:0, search on cpu, Low Power Mode on.

| Method | nDCG@10 | Recall@100 | Index size (MB) | Search p50 (ms) | Search p95 (ms) | Query encode (ms) |
|---|---|---|---|---|---|---|
| BM25 (ours) | 0.6693 | 0.8859 | 4.06 | 0.31 | 0.6 | - |
| MiniLM-L6 bi-encoder | 0.6451 | 0.9250 | 7.59 | 0.16 | 0.97 | 2.53 |
| ColBERTv2 exact (fp16) | 0.6917 | 0.9253 | 298.19 | 229.16 | 457.66 | 10.93 |
| ColBERTv2 PLAID 2-bit | 0.6894 | 0.9260 | 52.49 | 139.82 | 166.38 | 10.93 |
| ColBERTv2 PLAID 1-bit | 0.6873 | 0.9220 | 33.86 | 131.95 | 166.06 | 10.93 |

| Codec | bytes/vector | vs fp16 | mean cosine(orig, decompressed) | p1 cosine | centroids |
|---|---|---|---|---|---|
| 2bit | 36 | 7.11x | 0.9804 | 0.8842 | 16384 |
| 1bit | 20 | 12.8x | 0.9558 | 0.8083 | 16384 |
