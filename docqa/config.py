"""Project defaults shared by the Streamlit app and CLI tools."""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BEST_CHUNK_SIZE = 300
BEST_OVERLAP = 45
DEMO_INDEX_DIR = REPO_ROOT / "demo_index"
LOCAL_INDEX_DIR = REPO_ROOT / "data" / "chroma"
