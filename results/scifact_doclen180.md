# BEIR SciFact (test): 5183 docs, 300 queries, 815632 ColBERT token embeddings

Hardware: arm64 / Darwin 25.6.0, torch 2.15.0, encoding on mps:0, search on cpu, Low Power Mode on.

| Method | nDCG@10 | Recall@100 | Index size (MB) | Search p50 (ms) | Search p95 (ms) | Query encode (ms) |
|---|---|---|---|---|---|---|
| BM25 (ours) | 0.6693 | 0.8859 | 4.06 | 0.26 | 0.49 | - |
| MiniLM-L6 bi-encoder | 0.6451 | 0.9250 | 7.59 | 0.12 | 0.47 | 4.88 |
| ColBERTv2 exact (fp16) | 0.6464 | 0.8942 | 199.13 | 170.03 | 227.53 | 18.52 |
| ColBERTv2 PLAID 2-bit | 0.6469 | 0.8942 | 33.86 | 156.71 | 224.98 | 18.52 |
| ColBERTv2 PLAID 1-bit | 0.6449 | 0.8909 | 21.41 | 82.77 | 108.32 | 18.52 |

| Codec | bytes/vector | vs fp16 | mean cosine(orig, decompressed) | p1 cosine | centroids |
|---|---|---|---|---|---|
| 2bit | 36 | 7.11x | 0.9745 | 0.8499 | 8192 |
| 1bit | 20 | 12.8x | 0.9424 | 0.7513 | 8192 |
