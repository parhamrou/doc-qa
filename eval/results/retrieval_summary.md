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
| A. Dense (bge-small) | 0.40 | 0.343 | 0.354 | 0.30 | 0.60 | 77.5 | 91.4 |
| B. BM25 | 0.56 | 0.407 | 0.416 | 0.32 | 0.44 | 2.6 | 6.3 |
| C. Hybrid (RRF) | 0.52 | 0.384 | 0.398 | 0.32 | 0.48 | 92.5 | 164.0 |
| D. Hybrid + cross-encoder | 0.60 | 0.471 | 0.476 | 0.38 | 0.40 | 1721.4 | 2665.5 |

## Breakdown by query kind

| Setup | Kind | Queries | Recall@5 | MRR@5 | Top-1 | Zero-result rate | p95 latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| A. Dense (bge-small) | natural | 20 | 0.65 | 0.592 | 0.55 | 0.35 | 94.0 |
| A. Dense (bge-small) | exact | 30 | 0.23 | 0.178 | 0.13 | 0.77 | 85.3 |
| B. BM25 | natural | 20 | 0.65 | 0.475 | 0.40 | 0.35 | 6.9 |
| B. BM25 | exact | 30 | 0.50 | 0.361 | 0.27 | 0.50 | 3.3 |
| C. Hybrid (RRF) | natural | 20 | 0.70 | 0.552 | 0.50 | 0.30 | 111.4 |
| C. Hybrid (RRF) | exact | 30 | 0.40 | 0.272 | 0.20 | 0.60 | 291.9 |
| D. Hybrid + cross-encoder | natural | 20 | 0.75 | 0.622 | 0.55 | 0.25 | 2182.9 |
| D. Hybrid + cross-encoder | exact | 30 | 0.50 | 0.369 | 0.27 | 0.50 | 2698.4 |

## Query-level changes vs dense

- B. BM25: +11 gained (q09, q19, q20, r01, r03, r04, r06, r12, r13, r14, r17); -3 lost (q01, q10, q14)
- C. Hybrid (RRF): +7 gained (q09, q20, r01, r03, r04, r06, r17); -1 lost (q01)
- D. Hybrid + cross-encoder: +10 gained (q07, q20, r01, r03, r04, r06, r12, r14, r16, r17); -0 lost (none)
