"""Streamlit chat app for Document Q&A with Citations."""

import contextlib
import os
import pathlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from docqa import config
from docqa.answering import answer, prompt, retrieve
from docqa.index import embedder, store
from docqa.llm import factory
from docqa.ui import helpers

st.set_page_config(page_title="doc-qa", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder() -> embedder.Embedder:
    return embedder.Embedder()


@st.cache_resource(show_spinner="Loading vector index…")
def get_store(index_dir: str) -> store.ChunkStore:
    return store.ChunkStore(pathlib.Path(index_dir))


@st.cache_resource(show_spinner="Loading retriever…")
def get_retriever(mode: str, index_dir: str):
    return retrieve.create_retriever(mode, get_embedder(), get_store(index_dir))


@st.cache_resource(show_spinner="Connecting to the LLM…")
def get_chat_model():
    return factory.create_chat_model()


def _load_secrets() -> None:
    load_dotenv()
    with contextlib.suppress(Exception):
        helpers.load_secrets_into_env(st.secrets)


def _mode_from_env() -> str:
    try:
        return config.resolve_retrieval_mode(os.environ.get("RETRIEVAL_MODE"))
    except ValueError:
        return config.DEFAULT_RETRIEVAL_MODE


def _threshold_from_env(mode: str) -> float:
    try:
        return config.resolve_score_threshold(mode, os.environ.get("REFUSAL_SCORE_THRESHOLD"))
    except ValueError:
        return config.DEFAULT_SCORE_THRESHOLDS[mode]


def _llm_label() -> str:
    provider = (os.environ.get("LLM_PROVIDER") or factory.DEFAULT_PROVIDER).strip().lower()
    model = (os.environ.get("LLM_MODEL") or "").strip() or factory.DEFAULT_MODELS.get(provider, "?")
    return f"{provider} · {model}"


def _llm_configured() -> bool:
    provider = (os.environ.get("LLM_PROVIDER") or factory.DEFAULT_PROVIDER).strip().lower()
    key_env = factory.PROVIDER_KEY_ENV.get(provider)
    return bool(os.environ.get("LLM_API_KEY") or (key_env and os.environ.get(key_env)))


def render_assistant(payload: dict) -> None:
    """Renders answer text, citations, invalid-citation warnings, retrieved chunks and query stats."""
    st.markdown(payload["answer"])
    if payload["refused"]:
        st.info(f"Refused with `I don't know.` — reason: `{payload['refusal_reason']}`")
    if payload["citations"]:
        st.markdown(f"**Sources:** {helpers.format_citations(payload['citations'])}")
    if payload["invalid_citations"]:
        st.warning(
            "Invalid citations (not found in the retrieved context): "
            f"{helpers.format_citations(payload['invalid_citations'])}"
        )
    if (
        not payload["refused"]
        and payload["answer"].strip() != prompt.REFUSAL
        and not payload["citations"]
        and not payload["invalid_citations"]
    ):
        st.warning("The answer did not include any citations.")
    chunks = payload["retrieved"]
    if chunks:
        used_count = sum(1 for chunk in chunks if chunk["used"])
        with st.expander(f"Retrieved chunks ({len(chunks)} · {used_count} used in prompt)"):
            for index, chunk in enumerate(chunks, start=1):
                marker = "used in prompt" if chunk["used"] else "not in prompt"
                confidence = (
                    f" · gate confidence `{chunk['gate_score']:.3f}`" if chunk.get("gate_score") is not None else ""
                )
                st.markdown(
                    f"**[{index}] {chunk['source']}, page {chunk['page']}, chunk {chunk['index']}** · "
                    f"score `{chunk['score']:.3f}`{confidence} · {marker}"
                )
                text = chunk["text"]
                st.caption(text[:500] + ("…" if len(text) > 500 else ""))
    with st.expander("Query stats"):
        st.markdown(helpers.format_stats(payload["stats"]))


def main() -> None:
    _load_secrets()
    mode = _mode_from_env()
    threshold = _threshold_from_env(mode)
    demo_index = config.DEMO_INDEX_DIR if config.DEMO_INDEX_DIR.exists() else config.LOCAL_INDEX_DIR
    if "index_dir" not in st.session_state:
        st.session_state.index_dir = str(demo_index)
        st.session_state.index_label = "Demo corpus (3 NIST AI-risk PDFs)"
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.title("doc-qa")
    st.caption(
        "Document Q&A with citations — answers come only from the documents, every answer cites file + page, "
        "and weak evidence returns “I don't know.”"
    )

    with st.sidebar:
        st.header("Documents")
        st.markdown(f"**Current index:** {st.session_state.index_label}")
        uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if st.button("Index uploaded PDFs", type="primary", disabled=not uploaded):
            with st.spinner("Indexing uploaded PDFs…"):
                try:
                    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="docqa_upload_"))
                    index_dir = helpers.build_upload_index(
                        uploaded,
                        work_dir,
                        get_embedder(),
                        config.BEST_CHUNK_SIZE,
                        config.BEST_OVERLAP,
                    )
                except (OSError, ValueError) as error:
                    st.error(f"Could not index uploads: {error}")
                else:
                    st.session_state.index_dir = str(index_dir)
                    st.session_state.index_label = f"Uploaded PDFs ({len(uploaded)} file(s))"
                    st.session_state.messages = []
                    st.rerun()
        if str(demo_index) != st.session_state.index_dir and demo_index.exists() and st.button("Use demo corpus"):
            st.session_state.index_dir = str(demo_index)
            st.session_state.index_label = "Demo corpus (3 NIST AI-risk PDFs)"
            st.session_state.messages = []
            st.rerun()
        st.divider()
        st.caption(
            f"Chunk size {config.BEST_CHUNK_SIZE} tokens · overlap {config.BEST_OVERLAP} · top-k 4 · "
            f"retrieval {mode} · refusal score {threshold:.3f}"
        )
        st.caption(f"LLM: {_llm_label()} · embeddings: {embedder.MODEL_NAME}")
        if not _llm_configured():
            st.warning("No LLM API key configured. Add GEMINI_API_KEY to .env locally or to Streamlit secrets.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_assistant(message["payload"])

    question = st.chat_input("Ask a question about the documents…")
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            chat_model = get_chat_model()
            retriever = get_retriever(mode, st.session_state.index_dir)
            answerer = answer.Answerer(
                retriever,
                chat_model,
                k=4,
                max_context_tokens=2000,
                max_output_tokens=512,
                score_threshold=threshold,
            )
            with st.spinner("Retrieving context and generating an answer…"):
                result = answerer.answer(question)
            payload = helpers.result_to_state(question, result)
            st.session_state.messages.append({"role": "assistant", "payload": payload})
            render_assistant(payload)
        except ValueError as error:
            st.error(f"Cannot answer: {error}")
        except Exception as error:  # noqa: BLE001 - surface API/network failures in the UI.
            st.error(f"Request failed: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
