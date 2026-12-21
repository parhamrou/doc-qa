# doc-qa evaluation summary

Conditions:
- Embedding model: `BAAI/bge-small-en-v1.5`
- Retrieval mode: `hybrid`
- Chat/judge model: `gemini-3.1-flash-lite` (provider `gemini`), judge temperature 0
- Questions: 18 total (12 answerable, 6 out-of-scope); retrieval k=4; context budget=2000 tokens
- Refusal threshold fixed at 0.65 (not calibrated on these questions); latency and costs are for answered queries unless noted.

| Chunk size | Overlap | Chunks | Threshold | hit@k | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out | Cost/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 45 | 640 | 0.650 | 0.42 | 0.33 | 6/12 (0+6) | 6/6 (4+2) | 5.00 | 4.33 | 4.17 | 10/0 | 2.12 / 3.68 | 1272/175 | $0.000000 |

Suggested chunk size by (hit@k, faithfulness, relevance, fewer false refusals): **300 tokens**.

- 300 tokens: judged 6/6 answered answerable questions, judge errors 0, uncited answers 0, gate refusals 0 answerable / 4 OOS, model refusals 6 answerable / 2 OOS, mean LLM latency 1.98s.
