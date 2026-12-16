# doc-qa

Document Q&A with citations: upload PDFs, ask questions, and get answers grounded only in those documents. Every
answer shows the source file and page, and the app says "I don't know" when the retrieved evidence is weak.

Built step by step as an AI-engineering project.

## Build progress

| # | Step | Status |
|---|---|---|
| 1 | Extract text from each PDF page and keep metadata (file name, page number) | ✅ |
| 2 | Split into chunks with overlap (start with 300–800 tokens) and keep the metadata | ✅ |
| 3 | Embed the chunks and store them in a vector database | ✅ |
| 4 | Retrieve the top-k chunks and build a prompt: answer only from this context | ✅ |
| 5 | Return the answer with citations (file + page) and show the retrieved chunks | ✅ |
| 6 | Add a refusal rule: if retrieval scores are low, say "I don't know" | ✅ |
| 7 | Deploy it (Streamlit Cloud or Hugging Face Spaces) and add the link to the resume | ⏳ |

Evaluation (after the pipeline works): 20 test questions with expected answers and hit rate@k, 3 chunk sizes compared,
latency and cost per query logged.

## Planned design

- **Hand-written pipeline** (extract → chunk → embed → retrieve → generate) instead of LangChain/LlamaIndex, so every
  step is explainable in an interview.
- **Local embeddings** with `sentence-transformers` (`all-MiniLM-L6-v2`), **Chroma** as the vector store, **Streamlit**
  for the chat UI. (Pending confirmation; local embeddings mean zero retrieval cost.)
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
python -m docqa.ingest.preview_chunks --pdf=data/corpus/NIST.AI.100-1.pdf --chunk_size=500 --overlap=75
python -m docqa.index.build                       # embed + persist Chroma index -> data/chroma/
python -m docqa.index.preview_search --query="What are the characteristics of trustworthy AI?" --k=3
python -m docqa.answering.preview_prompt --question="What are the characteristics of trustworthy AI?" --k=4
python -m docqa.evaluation.calibrate_refusal    # retrieval-only threshold sweep on eval/questions.json
cp .env.example .env    # then set GEMINI_API_KEY in .env
python -m docqa.answering.ask --question="What are the characteristics of trustworthy AI?" --k=4
```

LLM calls are configured by `.env` (copy `.env.example`): `LLM_PROVIDER` defaults to `gemini`, `LLM_MODEL` defaults
to `gemini-3.8-flash`, and `GEMINI_API_KEY` holds the key; OpenAI-compatible adapters cover OpenAI/Groq/OpenRouter and
an Anthropic adapter covers Claude. Keys are never committed. `ask` logs the answer, parsed citations, invalid
citations, retrieved chunks (marking any excluded by the context budget) and tokens/latency/cost per query; free-tier
cost defaults to $0 and paid rates can be set via `LLM_INPUT_COST_PER_MILLION_USD` /
`LLM_OUTPUT_COST_PER_MILLION_USD`.

The embedding model is `BAAI/bge-small-en-v1.5` (local, 512-token limit, 384 dims); the index build passes its
tokenizer to the chunker so chunks never exceed the model's limit. Chroma persists under `data/chroma/` (git-ignored)
with a `config.json` recording the model and chunking settings.

## Refusal gate

`ask` refuses without calling the LLM when the best chunk's cosine distance exceeds **0.35** (or no chunks fit
the context budget). The default was calibrated on `eval/questions.json` (20 answerable + 10 out-of-scope questions):
hit@4 = 13/20; threshold 0.35 gave 0/20 false refusals on answerable questions and refused 7/10 out-of-scope questions
(balanced accuracy 0.85). Override with `--distance_threshold=...` or `REFUSAL_DISTANCE_THRESHOLD` in `.env`; recalibrate
if you change the embedding model or chunking.

## Demo corpus

Three official NIST AI-risk publications (public domain, 259 pages total) — see `CORPUS.md` for sources, sizes and
checksums. `scripts/fetch_corpus.py` downloads them into `data/corpus/`; `data/` is git-ignored.

## Layout

- `docqa/ingest/extract.py` — PyMuPDF text extraction per page with `{source, page, text}` metadata
- `docqa/ingest/chunk.py` — sentence-aware token chunks with word overlap, keeping `{source, page, index, text}`
- `docqa/ingest/preview.py` — small CLI to inspect extraction on a PDF
- `docqa/ingest/preview_chunks.py` — small CLI to inspect chunk counts, token sizes and overlap on a PDF
- `docqa/index/embedder.py` — local `sentence-transformers` embedder (`bge-small-en-v1.5`) + tokenizer counting
- `docqa/index/store.py` — persistent Chroma store (cosine distance, metadata, source filter)
- `docqa/index/build.py` — CLI that extracts, chunks with the embedder tokenizer, embeds and persists the index
- `docqa/index/preview_search.py` — smoke-check search over the index
- `docqa/answering/retrieve.py` — `Retriever` (question embedding + top-k store search)
- `docqa/answering/prompt.py` — grounded prompt + citation labels + context token budget
- `docqa/answering/preview_prompt.py` — CLI to inspect retrieved chunks and the exact prompt
- `docqa/answering/answer.py` — grounded answer pipeline, refusal gate, `AnswerResult`, citation validation, token cost
- `docqa/answering/ask.py` — CLI that calls the configured LLM and prints answer, citations, chunks, refusal reason and stats
- `eval/questions.json` — 20 answerable questions (verified against NIST pages) + 10 out-of-scope questions
- `docqa/evaluation/questions.py` — eval-set loader/validator
- `docqa/evaluation/calibrate_refusal.py` — retrieval-only threshold sweep CLI (hit@k, false-refusal / out-of-scope trade-off)
- `docqa/llm/base.py` — provider-neutral `ChatMessage`, `Completion`, `ChatModel`
- `docqa/llm/openai_compat.py` / `anthropic_model.py` — provider adapters
- `docqa/llm/factory.py` — env-based provider selection (Gemini default, Groq/OpenRouter/OpenAI/Anthropic)
- `.env.example` — committed template for keys/provider/model settings
- `scripts/fetch_corpus.py` — downloads the demo corpus into `data/corpus/`
- `scripts/test.sh` — runs every `*_test.py` module
- `CORPUS.md` — corpus sources, licenses, page counts and checksums
