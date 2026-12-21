"""Project defaults shared by the Streamlit app and CLI tools."""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BEST_CHUNK_SIZE = 300
BEST_OVERLAP = 45
DEMO_INDEX_DIR = REPO_ROOT / "demo_index"
LOCAL_INDEX_DIR = REPO_ROOT / "data" / "chroma"

RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")
DEFAULT_RETRIEVAL_MODE = "hybrid"
DEFAULT_SCORE_THRESHOLDS = {
    "dense": 0.65,
    "hybrid": 0.65,
    "hybrid_rerank": -5.0,
}
DEFAULT_THRESHOLD_GRIDS = {
    "dense": (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    "hybrid": (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    "hybrid_rerank": (-6.0, -5.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0),
}


def resolve_retrieval_mode(raw: str | None) -> str:
    """Normalizes a retrieval mode name, falling back to the project default."""
    mode = (raw or DEFAULT_RETRIEVAL_MODE).strip().lower()
    if mode not in RETRIEVAL_MODES:
        allowed = ", ".join(RETRIEVAL_MODES)
        raise ValueError(f"RETRIEVAL_MODE must be one of {allowed}, got {raw!r}")
    return mode


def resolve_score_threshold(mode: str, raw: str | None) -> float:
    """Parses an override threshold or returns the calibrated default for `mode`."""
    if mode not in DEFAULT_SCORE_THRESHOLDS:
        allowed = ", ".join(RETRIEVAL_MODES)
        raise ValueError(f"mode must be one of {allowed}, got {mode!r}")
    if raw is None or not raw.strip():
        return DEFAULT_SCORE_THRESHOLDS[mode]
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"REFUSAL_SCORE_THRESHOLD must be a number, got {raw!r}") from error
