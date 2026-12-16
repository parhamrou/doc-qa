# doc-qa evaluation summary

Conditions:
- Embedding model: `BAAI/bge-small-en-v1.5`
- Chat/judge model: `gemini-3.1-flash-lite` (provider `gemini`), judge temperature 0
- Questions: 30 total (20 answerable, 10 out-of-scope); retrieval k=4; context budget=2000 tokens
- Refusal thresholds calibrated on this same small dev set (see README caveats); latency and costs are for answered queries unless noted.

| Chunk size | Overlap | Chunks | Threshold | hit@k | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out | Cost/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 45 | 640 | 0.35 | 0.65 | 0.55 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 2.09 / 4.35 | 1132/102 | $0.000000 |
| 400 | 60 | 511 | 0.35 | 0.60 | 0.40 | 3/20 (0+3) | 10/10 (7+3) | 4.82 | 4.65 | 4.53 | 22/0 | 2.33 / 5.94 | 1372/119 | $0.000000 |
| 500 | 75 | 401 | 0.35 | 0.65 | 0.50 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 2.22 / 5.34 | 1559/110 | $0.000000 |

Suggested chunk size by (hit@k, faithfulness, relevance, fewer false refusals): **300 tokens**.

- 300 tokens: judged 15/15 answered answerable questions, judge errors 0, uncited answers 0, gate refusals 0 answerable / 7 OOS, model refusals 5 answerable / 3 OOS, mean LLM latency 2.04s.
- 400 tokens: judged 17/17 answered answerable questions, judge errors 0, uncited answers 0, gate refusals 0 answerable / 7 OOS, model refusals 3 answerable / 3 OOS, mean LLM latency 2.29s.
- 500 tokens: judged 15/15 answered answerable questions, judge errors 0, uncited answers 0, gate refusals 0 answerable / 7 OOS, model refusals 5 answerable / 3 OOS, mean LLM latency 2.18s.
