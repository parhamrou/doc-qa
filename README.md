# doc-qa

**Document Q&A with Citations** — upload PDFs, ask questions, and get answers grounded only in those documents. Every
answer cites its source file and page, and the app says “I don't know.” when the retrieved evidence is weak.

[**Live app**](https://docragquestionanswer.streamlit.app/) · [GitHub](https://github.com/parhamrou/doc-qa)

Built step by step as an AI-engineering portfolio project.

## Highlights

- **Hand-written RAG pipeline:** PyMuPDF page extraction → sentence-aware chunks with overlap → local
  `bge-small-en-v1.5` embeddings in Chroma → selectable retrieval mode (dense, hybrid BM25 + RRF, or hybrid +
  cross-encoder rerank) → grounded prompt with file + page citations → swappable LLM (Gemini default;
  OpenAI/Groq/OpenRouter/Anthropic adapters).
- **Refusal + citations:** score-based refusal gate calibrated per retrieval mode on 20 answerable + 10 out-of-scope
  questions (0/20 gate false refusals, 10/10 out-of-scope refused by gate + prompt); citations validated against
  retrieved chunks.
- **Chunk-size evaluation:** compared 300 / 400 / 500-token chunks on 3 NIST PDFs (259 pages); chose
  **300 tokens / 45 overlap** (hit@4 0.65, faithfulness / relevance 5.0 / 5.0 by LLM judge, ~2.1 s/query, $0 free tier).
- **Hybrid retrieval benchmark:** compared dense-only, BM25, RRF hybrid, and hybrid + cross-encoder reranking on 50
  gold-page queries (20 natural + 30 exact section-code lookups). Hybrid + reranker raised Recall@5 from 0.40 → 0.58,
  MRR@5 from 0.343 → 0.451, Top-1 from 0.30 → 0.36, and lowered zero-result rate from 0.60 → 0.42 (~1.8 s p50 CPU).
- **Streamlit app:** demo corpus + PDF upload, chat history, retrieved-chunk inspection, and latency/token/cost stats.
  104 tests passing.

## Build progress

| # | Step | Status |
|---|---|---|
| 1 | Extract text from each PDF page and keep metadata (file name, page number) | ✅ |
| 2 | Split into chunks with overlap (start with 300–800 tokens) and keep the metadata | ✅ |
| 3 | Embed the chunks and store them in a vector database | ✅ |
| 4 | Retrieve the top-k chunks and build a prompt: answer only from this context | ✅ |
| 5 | Return the answer with citations (file + page) and show the retrieved chunks | ✅ |
| 6 | Add a refusal rule: if retrieval scores are low, say "I don't know" | ✅ |
| 7 | Deploy it (Streamlit Cloud or Hugging Face Spaces) and add the link to the resume | ✅ |
| 8 | Extend retrieval: BM25 + RRF hybrid + cross-encoder reranking, benchmarked against dense | ✅ |
| 9 | Wire retrieval modes into the app/answering, add a per-mode score gate + end-to-end eval | ✅ |

## Design

- **Hand-written pipeline** (extract → chunk → embed → retrieve → generate) instead of LangChain/LlamaIndex, so every
  step is explainable in an interview.
- **Local embeddings** with `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 512-token limit, 384 dims), **Chroma**
  as the vector store, **Streamlit** for the chat UI. Local embeddings mean zero retrieval cost.
- **Swappable LLM provider:** the generation step talks to a `ChatModel` interface; adapters wrap OpenAI-compatible
  APIs (OpenAI, Groq, OpenRouter, Gemini-compatible endpoint) and Anthropic. Provider, model and key come from env
  vars / Streamlit secrets, so moving from Claude/OpenAI to a free-tier provider is configuration, not code.
- **Real open-license PDFs** downloaded to `data/` (git-ignored) from public corpora; evaluation questions come from a
  real benchmark or are written against real documents, never fabricated sample text.

## Running it

Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

scripts/test.sh
python scripts/fetch_corpus.py                    # demo PDFs -> data/corpus/ (git-ignored)
python -m docqa.ingest.preview --pdf=data/corpus/NIST.AI.100-1.pdf
python -m docqa.ingest.preview_chunks --pdf=data/corpus/NIST.AI.100-1.pdf
python -m docqa.index.build                       # embed + persist Chroma index -> data/chroma/
python -m docqa.index.preview_search --query="What are the characteristics of trustworthy AI?" --k=3
python -m docqa.answering.preview_prompt --question="What are the characteristics of trustworthy AI?" --k=4
python -m docqa.evaluation.calibrate_refusal --retrieval_mode=hybrid   # retrieval-only gate sweep
python -m docqa.evaluation.run_eval              # full 3-chunk-size comparison (needs LLM key)
python -m docqa.evaluation.run_eval --retrieval_mode=hybrid_rerank --sizes=300 --results_dir=eval/results_hybrid_rerank
python -m docqa.evaluation.retrieval_benchmark   # dense vs BM25 vs hybrid RRF vs hybrid+rerank (no LLM key)
cp .env.example .env    # then set GEMINI_API_KEY in .env
python -m docqa.answering.ask --question="What are the characteristics of trustworthy AI?" --k=4
streamlit run app.py
```

LLM calls are configured by `.env` (copy `.env.example`): `LLM_PROVIDER` defaults to `gemini`, `LLM_MODEL` defaults
to `gemini-3.1-flash-lite`, and `GEMINI_API_KEY` holds the key; OpenAI-compatible adapters cover OpenAI/Groq/OpenRouter and
an Anthropic adapter covers Claude. Keys are never committed. `ask` logs the answer, parsed citations, invalid
citations, retrieved chunks (marking any excluded by the context budget) and tokens/latency/cost per query; free-tier
cost defaults to $0 and paid rates can be set via `LLM_INPUT_COST_PER_MILLION_USD` /
`LLM_OUTPUT_COST_PER_MILLION_USD`.

The embedding model is `BAAI/bge-small-en-v1.5` (local, 512-token limit, 384 dims); the index build passes its
tokenizer to the chunker so chunks never exceed the model's limit. Chroma persists under `data/chroma/` (git-ignored)
with a `config.json` recording the model and chunking settings.

## Streamlit app

```bash
streamlit run app.py
```

The app ships with the NIST AI-risk demo corpus (`demo_index/`), supports uploading PDFs (indexed for the session
with the winning chunk size), and shows each answer with inline citations, invalid-citation warnings, retrieved chunks
with scores, and query stats. Retrieval mode is configured with `RETRIEVAL_MODE` (`dense`, `hybrid` or `hybrid_rerank`;
default `hybrid`). Locally, configuration comes from `.env`; on Streamlit Cloud/HF Spaces use app secrets
(`GEMINI_API_KEY`, optional `LLM_PROVIDER`/`LLM_MODEL`/`RETRIEVAL_MODE`/`REFUSAL_SCORE_THRESHOLD`). User uploads are
kept in a temporary directory only.

## Refusal gate

`ask` refuses without calling the LLM when the top chunk's **gate confidence** is below the mode's threshold (or no
chunk fits the context budget). Ranking score and gate confidence are separate because RRF sums are rank-based and
saturate across queries:

| `RETRIEVAL_MODE` | Ranking score | Gate confidence | Calibrated threshold (300-token index) |
|---|---|---|---:|
| `dense` | cosine similarity (`1 − distance`) | same | 0.65 |
| `hybrid` | RRF sum (`k=60`) | dense top-1 similarity | 0.65 |
| `hybrid_rerank` | cross-encoder logit | same | −5.0 |

Calibration on `eval/questions.json` (20 answerable + 10 out-of-scope questions) reaches balanced accuracy 0.85 for all
three modes: **0/20 gate false refusals** on answerable questions and **7/10 out-of-scope refused** at the gate (the
prompt's own “I don't know.” instruction refuses the remaining 3/10). The dense score gate is the old 0.35 cosine
distance expressed as similarity (`1 − 0.35 = 0.65`). Override per run with `--score_threshold=...` or
`REFUSAL_SCORE_THRESHOLD` in `.env`; recalibrate (`calibrate_refusal --retrieval_mode=...`) if you change the embedding
model, chunking or reranker.

## Evaluation results

Full report and raw per-question records: `eval/results/summary.md`, `eval/results/runs.json`. Conditions: 3 NIST PDFs
(259 pages), 20 answerable + 10 out-of-scope questions, embedding `BAAI/bge-small-en-v1.5`, chat/judge
`gemini-3.1-flash-lite` (temperature 0), retrieval k=4, context budget 2000 tokens, free-tier cost $0. Chunk sizes
were capped at the embedder's 512-token limit, so we compared 300/400/500 instead of going to 800. This table was
produced with dense retrieval and the earlier cosine-distance gate (0.35 = similarity 0.65 in the unified score).

| Chunk size | Chunks | Threshold | hit@4 | Top-1 | Refused answerable (gate+model) | Refused out-of-scope (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | Latency mean/p95 (s) | Tokens in/out |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **300** | 640 | 0.35 | **0.65** | **0.55** | 5/20 (0+5) | 10/10 (7+3) | **5.00** | **5.00** | **4.93** | 19/0 | **2.09 / 4.35** | **1132/102** |
| 400 | 511 | 0.35 | 0.60 | 0.40 | 3/20 (0+3) | 10/10 (7+3) | 4.82 | 4.65 | 4.53 | 22/0 | 2.33 / 5.94 | 1372/119 |
| 500 | 401 | 0.35 | 0.65 | 0.50 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 2.22 / 5.34 | 1559/110 |

**Chosen: 300 tokens / 45 overlap** — ties 500 on hit@4 and judge scores, but has better top-1 retrieval, lower latency
and ~27% fewer input tokens. `docqa/config.py`, `build.py`, `demo_index/` and the app use 300/45.

### Retrieval modes wired into the app (300-token index)

End-to-end 30-question eval with `--retrieval_mode=hybrid` (`eval/results_hybrid/summary.md`, `runs.json`). The dense
row is the 300-token baseline above (its old distance threshold 0.35 = similarity 0.65).

| Mode | Threshold | hit@4 | Top-1 | Refused answerable (gate+model) | Refused out-of-scope (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | Tokens in/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.65 | 0.65 | 0.55 | 5/20 (0+5) | 10/10 (7+3) | 5.00 | 5.00 | 4.93 | 19/0 | 1132/102 |
| **hybrid (default)** | 0.65 | 0.65 | 0.50 | 4/20 (0+4) | 10/10 (7+3) | 5.00 | 5.00 | 4.88 | 26/0 | 1171/98 |

- Hybrid keeps gate false refusals at **0/20**, cuts honest model refusals 5 → 4, and has the better 50-query retrieval
  ranking (Recall@5 0.52 vs 0.40, MRR@5 0.384 vs 0.343) at ~20 ms extra retrieval latency.
- **Latency caveat:** the hybrid run hit Gemini free-tier throttling — mean LLM/total latency 16.16 / 16.41 s (p95
  total 85.02 s) versus 2.09 s in the earlier dense run; retrieval-only latency from the benchmark is ~0.10 s.
- `hybrid_rerank` is calibrated (0/20 gate false refusals, 7/10 out-of-scope refused at threshold −5.0) and ranks best
  (Recall@5 0.58, MRR@5 0.451), but adds ~1.8 s CPU per query and was not the default; select it with
  `RETRIEVAL_MODE=hybrid_rerank`.

### Hybrid retrieval benchmark

Full report and per-query ranks: `eval/results/retrieval_summary.md`,
`eval/results/retrieval_summary.json`. This benchmark is retrieval-only (no LLM calls): 50 gold-page queries over the
same 640-chunk index — 20 natural questions carried over from `eval/questions.json` plus 30 exact section/action-code
lookups in `eval/retrieval_questions.json` (gold page verified against the NIST PDFs). Dense uses
`BAAI/bge-small-en-v1.5`; BM25 is `rank-bm25` over lowercase alphanumeric tokens that keep numbers like `1.4` and
`600-1`; hybrid fetches 50 candidates from each retriever and fuses them with RRF (`k=60`); the cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks the top 20 fused candidates. Defaults were not tuned on this set.

| Setup | Recall@5 | MRR@5 | MRR@10 | Top-1 | Zero-result rate | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Dense (bge-small) | 0.40 | 0.343 | 0.354 | 0.30 | 0.60 | 80.9 | 103.1 |
| B. BM25 | 0.54 | 0.376 | 0.383 | 0.28 | 0.46 | 4.0 | 6.3 |
| C. Hybrid (RRF) | 0.52 | 0.384 | 0.397 | 0.32 | 0.48 | 101.2 | 208.7 |
| D. Hybrid + cross-encoder | **0.58** | **0.451** | **0.456** | **0.36** | **0.42** | 1779.9 | 2775.2 |

Breakdown (Recall@5 / MRR@5):

| Setup | Natural (20) | Exact (30) |
|---|---|---|
| A. Dense | 0.65 / 0.592 | 0.23 / 0.178 |
| B. BM25 | 0.65 / 0.473 | 0.47 / 0.311 |
| C. Hybrid (RRF) | **0.75** / 0.562 | 0.37 / 0.265 |
| D. Hybrid + cross-encoder | **0.75** / **0.622** | 0.47 / **0.336** |

- **Takeaway:** dense handles paraphrased questions but misses exact section/action codes (Recall@5 0.23 on exact
  queries); BM25 is 30× faster and recovers many of those (0.47) but misses natural questions with no token overlap;
  RRF raises natural recall to 0.75; the cross-encoder gives the best overall ordering (Recall@5 0.58, MRR@5 0.451)
  at ~1.8 s p50 CPU latency per query. This is why the benchmark was added: it quantifies the cost/benefit before
  wiring hybrid retrieval into the live app.
- **Caveats:** 50 queries hand-labeled at page granularity; a hit only checks the gold page, not the chunk; defaults
  are untuned; latency is laptop CPU wall-clock. The Playbook's table-of-contents pages repeat every section code and
  dominate BM25 for Playbook exact lookups, so the gold content page often falls outside the candidate pool — the
  exact-query score should not be read as BM25's ceiling.

### Limitations and next steps

- **Small dev set, same set used for threshold calibration** → these numbers are not a generalization estimate;
  a held-out eval set and a larger question pool would make the comparison stronger.
- **LLM-as-judge is the same model family** as the generator → possible self-preference/leniency; temperature 0 and a
  strict JSON rubric reduce noise, but a human spot-check or a second judge model would be stronger.
- At 300 tokens dense refused 5/20 answerable questions by the model and hybrid 4/20 (gold page missed; the model
  honestly said “I don't know.”); the refusal **gate itself** refused 0/20 answerable in both modes.
- The retrieval benchmark uses a small hand-labeled 50-query set (20 natural + 30 exact) and untuned defaults; the
  reranker adds ~1.8 s CPU latency per query and its logit threshold (−5.0) is calibrated on the same 30 questions,
  not yet validated end-to-end.
- The hybrid end-to-end run was throttled by the free-tier LLM quota, so its latency numbers are not representative.
- 3/10 out-of-scope questions are related-but-absent from the corpus and pass the dense-similarity gate (similarity
  0.74–0.78); the prompt instruction catches them (3 model refusals) even though the gate only refuses 7/10.
- Playbook table-of-contents pages repeat every section code and outrank content pages for BM25 exact lookups
  (documented caveat; TOC filtering not implemented yet).
- Citation parsing was fixed during evaluation to handle multi-citation brackets (`[file, p. 25, p. 8]`); recomputed
  citation validity is 19/0 (300), 22/0 (400), 19/0 (500) dense and 26/0 (hybrid 300).

## Demo corpus

Three official NIST AI-risk publications (public domain, 259 pages total) — see `CORPUS.md` for sources, sizes and
checksums. `scripts/fetch_corpus.py` downloads them into `data/corpus/`; `data/` is git-ignored. `demo_index/` is the
committed prebuilt Chroma index for deployment; rebuild it with `python scripts/build_demo_index.py` after changing the
chunk size or corpus.

## Deployment

- **Live app:** https://docragquestionanswer.streamlit.app/
- **GitHub:** https://github.com/parhamrou/doc-qa
- Local/fallback deployment steps: `DEPLOY.md` (Streamlit Community Cloud + Hugging Face Spaces).

## License

Code is released under the [MIT License](LICENSE). The demo corpus consists of US Government publications from NIST
(public domain; see `CORPUS.md` for sources), and the committed `demo_index/` is derived from them.

## Layout

- `docqa/ingest/extract.py` — PyMuPDF text extraction per page with `{source, page, text}` metadata
- `docqa/ingest/chunk.py` — sentence-aware token chunks with word overlap, keeping `{source, page, index, text}`
- `docqa/ingest/preview.py` — small CLI to inspect extraction on a PDF
- `docqa/ingest/preview_chunks.py` — small CLI to inspect chunk counts, token sizes and overlap on a PDF
- `docqa/index/embedder.py` — local `sentence-transformers` embedder (`bge-small-en-v1.5`) + tokenizer counting
- `docqa/index/store.py` — persistent Chroma store (cosine distance, metadata, source filter)
- `docqa/index/build.py` — CLI that extracts, chunks with the embedder tokenizer, embeds and persists the index
- `docqa/index/preview_search.py` — smoke-check search over the index
- `docqa/answering/retrieve.py` — dense `Retriever` (similarity hits) and `create_retriever(mode, …)` factory for dense / hybrid / hybrid_rerank
- `docqa/answering/prompt.py` — grounded prompt + citation labels + context token budget
- `docqa/answering/preview_prompt.py` — CLI to inspect retrieved chunks and the exact prompt
- `docqa/answering/answer.py` — grounded answer pipeline, score-based refusal gate, `AnswerResult`, citation validation, token cost
- `docqa/answering/ask.py` — CLI that calls the configured LLM and prints answer, citations, chunks, refusal reason and stats
- `docqa/retrieval/base.py` — shared `RetrievalHit` type (higher-is-better score + optional gate confidence) and retriever Protocol
- `docqa/retrieval/bm25.py` — BM25Okapi lexical retriever over stored chunks with section-code-safe tokenization
- `docqa/retrieval/fusion.py` — Reciprocal Rank Fusion (rank-only, `k=60` default)
- `docqa/retrieval/rerank.py` — cross-encoder reranker with injectable scorer for tests
- `docqa/retrieval/hybrid.py` — dense + BM25 candidate fetch → RRF → optional rerank
- `eval/questions.json` — 20 answerable questions (verified against NIST pages) + 10 out-of-scope questions
- `eval/retrieval_questions.json` — 50 gold-page retrieval queries (20 natural + 30 exact section/action-code lookups)
- `docqa/evaluation/questions.py` — eval-set loader/validator
- `docqa/evaluation/calibrate_refusal.py` — retrieval-only threshold sweep CLI (hit@k, false-refusal / out-of-scope trade-off)
- `docqa/evaluation/judge.py` — LLM-as-judge rubric + strict JSON parser
- `docqa/evaluation/run_eval.py` — compares 3 chunk sizes, generates/judges answers, writes `eval/results/`
- `docqa/evaluation/retrieval_questions.py` — retrieval benchmark query loader/validator
- `docqa/evaluation/retrieval_benchmark.py` — dense vs BM25 vs hybrid RRF vs hybrid + cross-encoder CLI
- `docqa/config.py` — chosen chunk size/overlap, retrieval mode default, per-mode calibrated thresholds/grids and path defaults
- `app.py` + `docqa/ui/helpers.py` — Streamlit chat app (demo corpus + PDF upload, citations, chunks, stats)
- `scripts/build_demo_index.py` — rebuilds the committed `demo_index/` from `data/corpus/`
- `demo_index/` — prebuilt Chroma index for the NIST demo corpus (public domain, 300-token chunks)
- `eval/results/` — chunk-size and retrieval-benchmark summaries plus raw per-query results; `eval/results_hybrid/` — hybrid end-to-end eval summary + runs
- `DEPLOY.md` — GitHub + Streamlit Cloud / HF Spaces deployment steps and secrets
- `LICENSE` — MIT license for the code
- `docqa/llm/base.py` — provider-neutral `ChatMessage`, `Completion`, `ChatModel`
- `docqa/llm/openai_compat.py` / `anthropic_model.py` — provider adapters
- `docqa/llm/factory.py` — env-based provider selection (Gemini default, Groq/OpenRouter/OpenAI/Anthropic)
- `.env.example` — committed template for keys/provider/model settings
- `scripts/fetch_corpus.py` — downloads the demo corpus into `data/corpus/`
- `scripts/test.sh` — runs every `*_test.py` module
- `CORPUS.md` — corpus sources, licenses, page counts and checksums
