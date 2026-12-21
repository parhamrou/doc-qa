# doc-qa

**Document Q&A with Citations** — upload PDFs, ask questions, and get answers grounded only in those documents.
Every answer cites its source file and page, and the app says “I don't know.” when the retrieved evidence is weak.

[**Live app**](https://docragquestionanswer.streamlit.app/) · [GitHub](https://github.com/parhamrou/doc-qa)

## What it does

A hand-written RAG (Retrieval-Augmented Generation) pipeline over real public-domain NIST AI-risk PDFs:

- **Upload or use the demo corpus:** 3 NIST AI-risk publications (259 pages); the app ships with a prebuilt index
  and can index user-uploaded PDFs per session.
- **Retrieve with selectable modes:** dense (cosine), hybrid BM25 + Reciprocal Rank Fusion, or hybrid + cross-encoder
  reranking.
- **Grounded answers with citations:** the LLM answers only from retrieved context and cites `[file name, p. page]`;
  citations are parsed and validated against the chunks actually placed in the prompt.
- **Refusal when evidence is weak:** a per-mode calibrated confidence gate refuses before calling the LLM; the prompt
  has a second `I don't know.` rule for related-but-absent questions.
- **Swappable LLM provider:** Gemini default (free tier), plus OpenAI/Groq/OpenRouter-compatible adapters and Anthropic,
  configured by environment variables or Streamlit secrets.

**109 tests passing, ruff clean, GitHub Actions CI.**

## Architecture

```
PDFs ──► PyMuPDF page extraction + metadata ──► sentence-aware chunks (300 tokens / 45 overlap)
     ──► local bge-small-en-v1.5 embeddings ──► Chroma persistent cosine index

question ──► retrieval mode: dense | hybrid (BM25 + RRF) | hybrid + cross-encoder rerank
         ──► refusal gate (confidence < mode threshold → "I don't know.", no LLM call)
         ──► grounded prompt with [file, p. page] labels and 2000-token context budget
         ──► swappable LLM ──► parse + validate citations ──► answer, sources, chunks, stats
```

### Retrieval modes and refusal gate

All retrieval modes return a higher-is-better ranking score, but refusal is gated on a separate calibrated
**gate confidence** (RRF sums saturate and are not reliable refusal scores):

| `RETRIEVAL_MODE` | Ranking score | Gate confidence | Calibrated threshold (300-token index) |
|---|---|---|---:|
| `dense` | cosine similarity (`1 − distance`) | same | 0.65 |
| `hybrid` (default) | RRF sum (`k=60`) | dense top-1 similarity | 0.65 |
| `hybrid_rerank` | cross-encoder logit | same | −5.0 |

- Weights and defaults: top-k = 4, dense + BM25 fetch 50 candidates each, RRF `k=60`, cross-encoder
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks the fused top 20.
- Calibration on the 20 answerable + 10 out-of-scope dev questions gives balanced accuracy 0.85 for all three modes:
  **0/20 gate false refusals** and **7/10 out-of-scope refused at the gate**; the prompt's own `I don't know.` rule
  catches the remaining 3/10 (10/10 refused end-to-end).
- Override per run with `--score_threshold=...` or `REFUSAL_SCORE_THRESHOLD` in `.env`; recalibrate with
  `python -m docqa.evaluation.calibrate_refusal --retrieval_mode=...` if the embedding model, chunking or reranker
  changes.

### Design notes

- **Hand-written pipeline** (extract → chunk → embed → retrieve → generate) instead of LangChain/LlamaIndex, so each
  stage is small, testable and explainable.
- **Local embeddings** with `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 384 dims, 512-token limit) in **Chroma**:
  zero retrieval cost and no document data leaves the machine. Chroma persists under `data/chroma/` (git-ignored).
- **Swappable LLM layer** behind a `ChatModel` interface; keys come from `.env` / Streamlit secrets and are never
  committed.
- **Real open-license corpus:** official NIST publications (public domain) fetched with checksums in `CORPUS.md`;
  evaluation questions are written against real pages, never fabricated sample text.
- **TOC filtering:** BM25 excludes detected table-of-contents pages (4 of 259 pages) so repeated section codes don't
  dominate exact-code lookups.

## Evaluation

Conditions unless noted: 300-token chunks with 45 overlap (640 chunks), retrieval k=4, context budget 2000 tokens,
embedding `BAAI/bge-small-en-v1.5`, chat/judge model `gemini-3.1-flash-lite` (judge temperature 0), free-tier cost
$0/query.

### Chunk-size comparison (dense, dev set: 20 answerable + 10 out-of-scope)

| Chunk size | Chunks | hit@4 | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **300** | 640 | **0.65** | **0.55** | 5/20 (0+5) | 10/10 (7+3) | **5.00** | **5.00** | **4.93** | 19/0 | **2.09 / 4.35** | **1132/102** |
| 400 | 511 | 0.60 | 0.40 | 3/20 (0+3) | 10/10 (7+3) | 4.82 | 4.65 | 4.53 | 22/0 | 2.33 / 5.94 | 1372/119 |
| 500 | 401 | 0.65 | 0.50 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 2.22 / 5.34 | 1559/110 |

**300 tokens / 45 overlap** is used in the index, demo app and defaults: it ties 500 on hit@4 and judge scores with
better Top-1, lower latency and ~27% fewer input tokens; 400 is weaker. The 5/20 answerable refusals at 300/500 were
**model** refusals when retrieval missed the gold page — the gate itself had 0/20 false refusals. Detailed raw runs:
`eval/results/summary.md`, `eval/results/runs.json`.

### Retrieval modes end-to-end (dev set, 300 tokens)

| Mode | Threshold | hit@4 | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Relevance | Correctness | Citations valid/invalid | Tokens in/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.65 | 0.65 | 0.55 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 1132/102 |
| **hybrid (default)** | 0.65 | 0.65 | 0.50 | 4/20 (0+4) | 10/10 (7+3) | 5.00 | 5.00 | 4.88 | 26/0 | 1171/98 |

- Hybrid keeps gate false refusals at 0/20, reduces honest model refusals 5 → 4, and has better retrieval ranking
  (see benchmark below) at ~20 ms extra retrieval latency.
- `hybrid_rerank` is calibrated (0/20 gate false refusals, 7/10 out-of-scope refused at −5.0) and ranks best, but adds
  ~1.7 s CPU per query; it is opt-in via `RETRIEVAL_MODE=hybrid_rerank`.
- **Latency note:** the dev hybrid e2e run hit Gemini free-tier throttling (16.41 s mean total latency vs 2.09 s for
  dense); retrieval itself is ~0.10 s. Raw run: `eval/results_hybrid/summary.md`.

### Held-out check (fresh 12 answerable + 6 out-of-scope)

18 new questions written against the NIST PDFs and never used for threshold calibration or chunk selection;
thresholds stay fixed at the calibrated values (`run_eval --fixed_threshold`).

**Retrieval-only** (`eval/results_holdout_retrieval.md`):

| Mode | Threshold | hit@4 | Gate false refusals | OOS refused at gate | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| dense | 0.65 | 6/12 (0.50) | 0/12 | 4/6 | 0.833 |
| hybrid | 0.65 | 5/12 (0.42) | 0/12 | 4/6 | 0.833 |
| hybrid_rerank | −5.0 | 6/12 (0.50) | 0/12 | 4/6 | 0.833 |

**End-to-end, default hybrid mode** (`eval/results_holdout_hybrid/summary.md`):

| Set | hit@4 | Top-1 | Refused answerable (gate+model) | Refused OOS (gate+model) | Faithfulness | Relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev (20+10) | 0.65 | 0.50 | 4/20 (0+4) | 10/10 (7+3) | 5.00 | 5.00 | 4.88 | 26/0 | 16.41 / 85.02 (throttled) | 1171/98 |
| **held-out (12+6)** | **0.42** | 0.33 | **6/12 (0+6)** | **6/6 (4+2)** | 5.00 | 4.33 | 4.17 | 10/0 | 2.12 / 3.68 | 1272/175 |

- Honest generalization gap: hit@4 drops 0.65 → 0.42 on held-out; 6/12 answerable questions were honestly refused by
  the model because retrieval missed the gold page (gate 0/12). Judge scores are on the 6 answered questions.
- The fixed gate thresholds did not overfit: 0/12 gate false refusals; 4/6 out-of-scope refused at the gate and 6/6
  with the prompt's refusal (the two related-but-absent questions pass similarity at 0.78–0.81).
- Paced requests (`--request_delay_seconds=12`) gave clean latency (2.12 s mean / 3.68 s p95).

### Retrieval benchmark (50 gold-page queries, no LLM calls)

`eval/retrieval_questions.json`: 20 natural questions + 30 exact section/action-code lookups; gold page `(file, page)`
verified against the NIST PDFs. Hybrid fetches 50 candidates per retriever, fuses with RRF (`k=60`), and optionally
reranks the top 20 with a cross-encoder; BM25 excludes TOC pages. Details: `eval/results/retrieval_summary.md`.

| Setup | Recall@5 | MRR@5 | MRR@10 | Top-1 | Zero-result rate | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Dense (bge-small) | 0.40 | 0.343 | 0.354 | 0.30 | 0.60 | 77.5 | 91.4 |
| B. BM25 (TOC excluded) | 0.56 | 0.407 | 0.416 | 0.32 | 0.44 | 2.6 | 6.3 |
| C. Hybrid (RRF) | 0.52 | 0.384 | 0.398 | 0.32 | 0.48 | 92.5 | 164.0 |
| D. Hybrid + cross-encoder | **0.60** | **0.471** | **0.476** | **0.38** | **0.40** | 1721.4 | 2665.5 |

| Recall@5 / MRR@5 | Natural (20) | Exact (30) |
|---|---|---|
| A. Dense | 0.65 / 0.592 | 0.23 / 0.178 |
| B. BM25 (TOC excluded) | 0.65 / 0.475 | 0.50 / 0.361 |
| C. Hybrid (RRF) | 0.70 / 0.552 | 0.40 / 0.272 |
| D. Hybrid + cross-encoder | **0.75** / **0.622** | 0.50 / **0.369** |

- Dense handles paraphrase but misses exact section codes (exact Recall@5 0.23); BM25 is ~30× faster and recovers
  many of those (0.50) but misses natural questions without lexical overlap; RRF fuses both without score scaling;
  the cross-encoder gives the best ordering at ~1.7 s p50 CPU latency per query.
- **Caveats:** 50 hand-labelled queries at page granularity (a hit only checks the gold page, not the chunk), untuned
  defaults, laptop CPU wall-clock latency. The TOC heuristic (`docqa/retrieval/toc.py`) detects dot-leader or numbered
  “Table of Contents” pages (4 of 259); differently formatted TOCs could evade it, and dense retrieval still embeds
  TOC pages.

## Running locally

Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
scripts/test.sh

python scripts/fetch_corpus.py                    # NIST PDFs -> data/corpus/ (git-ignored)
python -m docqa.index.build                       # embed + persist index -> data/chroma/ (300/45)
cp .env.example .env                              # then set GEMINI_API_KEY in .env

python -m docqa.answering.ask --question="What are the characteristics of trustworthy AI?" --k=4
streamlit run app.py
```

Optional CLIs:

```bash
python -m docqa.ingest.preview --pdf=data/corpus/NIST.AI.100-1.pdf
python -m docqa.ingest.preview_chunks --pdf=data/corpus/NIST.AI.100-1.pdf
python -m docqa.index.preview_search --query="What are the characteristics of trustworthy AI?" --k=3
python -m docqa.answering.preview_prompt --question="What are the characteristics of trustworthy AI?" --k=4
python -m docqa.evaluation.calibrate_refusal --retrieval_mode=hybrid
python -m docqa.evaluation.retrieval_benchmark   # no LLM key needed
python -m docqa.evaluation.run_eval              # end-to-end eval (needs LLM key)
python scripts/build_demo_index.py               # rebuild committed demo_index/ from data/corpus
```

### Configuration

- **LLM:** copy `.env.example` to `.env`; set `GEMINI_API_KEY`, or switch `LLM_PROVIDER` to `openai`/`groq`/`openrouter`/
  `anthropic` with the matching key. `LLM_MODEL` defaults per provider (`gemini` → `gemini-3.1-flash-lite`).
  `LLM_INPUT_COST_PER_MILLION_USD` / `LLM_OUTPUT_COST_PER_MILLION_USD` default to 0 (free tier).
- **Retrieval:** `RETRIEVAL_MODE` = `dense` / `hybrid` (default) / `hybrid_rerank`; optional
  `REFUSAL_SCORE_THRESHOLD` overrides the calibrated gate threshold.
- Keys/secrets are never committed; `.env` and `.streamlit/secrets.toml` are git-ignored.

### Streamlit app & deployment

The app ships with the NIST demo corpus (`demo_index/`), supports uploading PDFs (indexed per session in a temp dir
with 300/45 chunks), and shows inline citations, invalid-citation warnings, retrieved chunks with scores/confidence,
and query stats (model, tokens, latency, cost). Locally configuration comes from `.env`; on Streamlit Cloud use app
secrets (`GEMINI_API_KEY`, optional `LLM_PROVIDER`, `LLM_MODEL`, `RETRIEVAL_MODE`, `REFUSAL_SCORE_THRESHOLD`). See
`DEPLOY.md` for Streamlit Cloud and Hugging Face Spaces steps.

- **Live app:** https://docragquestionanswer.streamlit.app/
- **Repo:** https://github.com/parhamrou/doc-qa

## Limitations & future work

- **Small eval sets:** dev 20+10 was reused for calibration/chunk selection; held-out 12+6 shows an honest
  generalization gap (hybrid hit@4 0.65 → 0.42) with 0/12 gate false refusals. Larger held-out sets and chunk-level
  labels would tighten estimates.
- **LLM-as-judge is the same model family** as the generator → possible leniency/self-preference; a second judge or
  human spot-check would strengthen evaluation.
- **Retrieval misses dominate errors** (5/20 dense, 4/20 hybrid model refusals on dev; 6/12 held-out); answer quality
  is judged only on answered questions.
- **Reranker is not end-to-end evaluated on held-out** and adds ~1.7 s CPU per query; the retrieval benchmark has
  untuned defaults, no significance test, and page-level labels.
- **TOC filtering is heuristic and lexical-only;** dense retrieval still embeds TOC pages and other TOC formats
  could evade detection. Hybrid RRF can shift slightly with filtering because fusion inputs change.
- **Citation validation checks provenance** `(file, page)` against used chunks, not claim-level entailment.
- **Demo limitations:** no auth/monitoring/adversarial injection suite; free-tier LLM data-use caveat (demo only, not
  private documents); latency measured on laptop CPU.

## Project layout

```
app.py                          Streamlit chat UI
docqa/config.py                 chunk/mode defaults, calibrated thresholds/grids, paths
demo_index/                     prebuilt 300-token Chroma index (640 chunks, 8.6 MB)
docqa/ingest/                   extract.py · chunk.py · preview.py · preview_chunks.py
docqa/index/                    embedder.py · store.py (Chroma) · builder.py · build.py · preview_search.py
docqa/answering/                retrieve.py (dense + mode factory) · prompt.py · answer.py · ask.py · preview_prompt.py
docqa/retrieval/                base.py · bm25.py · toc.py · fusion.py · rerank.py · hybrid.py
docqa/llm/                      base.py · openai_compat.py · anthropic_model.py · factory.py · retry.py
docqa/evaluation/               questions.py · refusal_metrics.py · calibrate_refusal.py · judge.py · run_eval.py
                                retrieval_questions.py · retrieval_benchmark.py
docqa/ui/helpers.py             state serialization, secrets, uploads
eval/questions.json             20 answerable + 10 OOS dev questions
eval/retrieval_questions.json   50 gold-page retrieval queries (20 natural + 30 exact)
eval/holdout_questions.json     18 fresh held-out questions (12 answerable + 6 OOS)
eval/results/                   dev chunk-size and retrieval-benchmark summaries + runs
eval/results_hybrid/            hybrid end-to-end dev summary + runs
eval/results_holdout_hybrid/    held-out end-to-end summary + runs
eval/results_holdout_retrieval.md  held-out retrieval-only results at fixed thresholds
scripts/                        fetch_corpus.py · build_demo_index.py · test.sh
.github/workflows/ci.yml        GitHub Actions (Python 3.11): ruff check/format + scripts/test.sh
DEPLOY.md · CORPUS.md · LICENSE · README.md · .env.example
```

## License

Code is released under the [MIT License](LICENSE). The demo corpus consists of US Government publications from NIST
(public domain; see `CORPUS.md` for sources), and the committed `demo_index/` is derived from them.
