# doc-qa evaluation summary

Conditions:
- Embedding model: `BAAI/bge-small-en-v1.5`
- Retrieval mode: `hybrid`
- Chat/judge model: `gemini-3.1-flash-lite` (provider `gemini`), judge temperature 0
- Questions: 30 total (20 answerable, 10 out-of-scope); retrieval k=4; context budget=2000 tokens
- Refusal thresholds calibrated on this same small dev set (see README caveats); latency and costs are for answered queries unless noted.

| Chunk size | Overlap | Chunks | Threshold | hit@k | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out | Cost/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 45 | 640 | 0.650 | 0.65 | 0.50 | 4/20 (0+4) | 10/10 (7+3) | 5.00 | 5.00 | 4.88 | 26/0 | 16.41 / 85.02 | 1171/98 | $0.000000 |

Suggested chunk size by (hit@k, faithfulness, relevance, fewer false refusals): **300 tokens**.

- 300 tokens: judged 16/16 answered answerable questions, judge errors 0, uncited answers 0, gate refusals 0 answerable / 7 OOS, model refusals 4 answerable / 3 OOS, mean LLM latency 16.16s.
