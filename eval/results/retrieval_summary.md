# doc-qa retrieval benchmark summary

Conditions:
- Index: `data/chroma` (640 chunks)
- Queries: 50 (20 natural, 30 exact gold-page queries)
- Embedding model: `BAAI/bge-small-en-v1.5`
- Reranker model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Depth: top-10 returned; recall@5; MRR@5 and MRR@10; Top-1; zero-result = 1 − recall@5
- Hybrid: candidate_k=50, rerank_candidates=20, RRF k=60
- Latency: per-query wall-clock on CPU (warm-up excluded); laptop-relative, not production SLOs.

## Overall

| Setup | Recall@5 | MRR@5 | MRR@10 | Top-1 | Zero-result rate | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Dense (bge-small) | 0.40 | 0.343 | 0.354 | 0.30 | 0.60 | 79.3 | 90.6 |
| B. BM25 | 0.54 | 0.376 | 0.383 | 0.28 | 0.46 | 2.6 | 5.9 |
| C. Hybrid (RRF) | 0.52 | 0.384 | 0.397 | 0.32 | 0.48 | 89.5 | 99.0 |
| D. Hybrid + cross-encoder | 0.58 | 0.451 | 0.456 | 0.36 | 0.42 | 1673.0 | 2040.2 |

## Breakdown by query kind

| Setup | Kind | Queries | Recall@5 | MRR@5 | Top-1 | Zero-result rate | p95 latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| A. Dense (bge-small) | natural | 20 | 0.65 | 0.592 | 0.55 | 0.35 | 89.6 |
| A. Dense (bge-small) | exact | 30 | 0.23 | 0.178 | 0.13 | 0.77 | 90.6 |
| B. BM25 | natural | 20 | 0.65 | 0.473 | 0.40 | 0.35 | 6.9 |
| B. BM25 | exact | 30 | 0.47 | 0.311 | 0.20 | 0.53 | 3.5 |
| C. Hybrid (RRF) | natural | 20 | 0.75 | 0.562 | 0.50 | 0.25 | 97.3 |
| C. Hybrid (RRF) | exact | 30 | 0.37 | 0.265 | 0.20 | 0.63 | 99.7 |
| D. Hybrid + cross-encoder | natural | 20 | 0.75 | 0.622 | 0.55 | 0.25 | 1943.6 |
| D. Hybrid + cross-encoder | exact | 30 | 0.47 | 0.336 | 0.23 | 0.53 | 2145.3 |

## Query-level changes vs dense

- B. BM25: +10 gained (q09, q19, q20, r03, r04, r06, r12, r13, r14, r17); -3 lost (q01, q10, q14)
- C. Hybrid (RRF): +7 gained (q09, q19, q20, r03, r04, r06, r17); -1 lost (q01)
- D. Hybrid + cross-encoder: +9 gained (q07, q20, r01, r03, r04, r06, r12, r14, r17); -0 lost (none)
