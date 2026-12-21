# Held-out retrieval evaluation (fixed thresholds)

Conditions:
- Questions: `eval/holdout_questions.json` (18 total: 12 answerable, 6 out-of-scope), written 2026-12-21, gold pages
  verified against the NIST PDFs; never used for threshold calibration or chunk-size selection.
- Index: `data/chroma` (300-token chunks / 45 overlap, 640 chunks, `BAAI/bge-small-en-v1.5`).
- Thresholds fixed from the dev calibration: dense 0.65, hybrid 0.65 (dense top-1 similarity), hybrid_rerank −5.0
  (cross-encoder logit). No re-tuning on the held-out set.
- Command pattern: `python -m docqa.evaluation.calibrate_refusal --questions=eval/holdout_questions.json
  --retrieval_mode=<mode> --thresholds=<threshold>` (retrieval only, no LLM calls).

| Mode | Threshold | hit@4 | Gate false refusals | Out-of-scope refused at gate | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| dense | 0.65 | 6/12 (0.50) | 0/12 | 4/6 | 0.833 |
| hybrid | 0.65 | 5/12 (0.42) | 0/12 | 4/6 | 0.833 |
| hybrid_rerank | −5.0 | 6/12 (0.50) | 0/12 | 4/6 | 0.833 |

Notes:
- The two out-of-scope questions that pass the gate are the related-but-absent ones ("federated learning" and
  "blockchain consensus mechanisms"), which both have dense top-1 similarity 0.78–0.81 against `NIST.AI.100-1.pdf` p. 47.
  They rely on the prompt's own `I don't know.` instruction, as in dev.
- Held-out hit@4 is lower than the dev set (dev: dense/hybrid 0.65, rerank 0.70), confirming the dev numbers were
  optimistic; the fixed gate thresholds still had 0/12 false refusals.
