# Demo corpus

Real documents, not hand-made samples. The corpus is three official NIST AI-risk publications — all US Government
works (public domain in the US), covering one coherent topic so the demo is easy to explain.

Download them into `data/corpus/` (git-ignored) with:

```bash
python scripts/fetch_corpus.py
```

| File | Source | Pages | Text chars | SHA-256 |
|---|---|---|---|---|
| `NIST.AI.100-1.pdf` | [AI Risk Management Framework (AI RMF 1.0)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) | 48 | 106,430 | `7576edb531d9…` |
| `NIST.AI.600-1.pdf` | [Generative AI Profile (NIST AI 600-1)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | 64 | 160,542 | `6e73620ab6b6…` |
| `AI_RMF_Playbook.pdf` | [AI RMF Playbook](https://airc.nist.gov/docs/AI_RMF_Playbook.pdf) | 147 | 340,336 | `65d6101d8065…` |

Total: 259 pages, ~607k characters, 5.8 MB, zero pages without a text layer (checked with `docqa.ingest.extract`).

Why these: official stable URLs, public-domain license, real multi-page layout with headings and tables, and the
material fits AI-engineering interviews. The 20 evaluation questions will be written against these actual pages in the
evaluation step (expected answer + source file/page); a public benchmark subset can be added later if we want an
external comparison.
