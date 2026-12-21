# Deploying doc-qa

- **Live app:** https://docragquestionanswer.streamlit.app/
- **GitHub:** https://github.com/parhamrou/doc-qa

The app is a Streamlit app (`app.py`) with a committed public-domain demo index (`demo_index/`).

## 1. Push to GitHub

Create an empty repository `parhamrou/doc-qa` on GitHub (no README/gitignore), then from the repo root:

```bash
git remote add origin git@github.com:parhamrou/doc-qa.git
git branch -M main
git push -u origin main
```

## 2. Streamlit Community Cloud (recommended first try)

1. Go to https://share.streamlit.io → **New app** → connect GitHub → choose `parhamrou/doc-qa`, branch `main`,
   main file `app.py`.
2. In **Advanced settings → Secrets**, paste:

   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-key"
   LLM_PROVIDER = "gemini"
   LLM_MODEL = "gemini-3.1-flash-lite"
   RETRIEVAL_MODE = "hybrid"
   ```

   `RETRIEVAL_MODE` is optional (`dense`, `hybrid` or `hybrid_rerank`); `REFUSAL_SCORE_THRESHOLD` overrides the
   calibrated per-mode refusal gate.

3. Deploy. First load downloads the embedding model (~130 MB) and may take 30-60 s; the committed `demo_index/`
   avoids rebuilding the corpus index.

If Streamlit Cloud runs out of memory or takes too long to install `torch`/`streamlit`, use Hugging Face Spaces:

## 3. Hugging Face Spaces (fallback with more RAM/CPU)

1. Create a new Space → SDK **Streamlit** → hardware **CPU basic** (free).
2. Push this repo to the Space repo (or upload the files), add the same secrets in **Settings → Variables and secrets**:
   `GEMINI_API_KEY`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.1-flash-lite` (optional: `RETRIEVAL_MODE`,
  `REFUSAL_SCORE_THRESHOLD`).
3. The Space runs `app.py` automatically; `requirements.txt` installs the dependencies.

## Notes

- Never commit `.env` or `.streamlit/secrets.toml` — both are git-ignored.
- User uploads live in a temporary directory per session (Streamlit Cloud/HF Spaces have ephemeral disk).
- The Gemini free tier can use prompts to improve Google products; the app is a demo, not for private documents on a
  free-tier key.
- After deployment, add the URL to `README.md` and the CV/tracker, and run a smoke test:
  "What are the characteristics of trustworthy AI?" should answer with a citation to `NIST.AI.100-1.pdf, p. 17`;
  "What is the capital of France?" should return `I don't know.` with reason `score_threshold`.
