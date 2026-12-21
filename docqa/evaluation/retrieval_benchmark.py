"""Compares dense, BM25, hybrid RRF and hybrid + cross-encoder retrieval on gold-page queries."""

import collections.abc
import json
import math
import pathlib
import time

import absl.app
import absl.flags
import absl.logging

from docqa.answering import retrieve
from docqa.evaluation import retrieval_questions
from docqa.index import embedder as embedder_module
from docqa.index import store
from docqa.retrieval import bm25, rerank
from docqa.retrieval import hybrid as hybrid_module
from docqa.retrieval.base import RetrievalHit

questions_path = absl.flags.DEFINE_string(
    name="questions", default="eval/retrieval_questions.json", help="Path to the retrieval benchmark JSON."
)
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
embedding_model = absl.flags.DEFINE_string(
    name="embedding_model", default=embedder_module.MODEL_NAME, help="Embedding model name."
)
reranker_model = absl.flags.DEFINE_string(
    name="reranker_model", default=rerank.DEFAULT_MODEL, help="Cross-encoder model."
)
depth = absl.flags.DEFINE_integer(name="depth", default=10, help="Number of hits returned per query.")
candidate_k = absl.flags.DEFINE_integer(
    name="candidate_k", default=50, help="Candidates fetched from dense and BM25 before fusion."
)
rerank_candidates = absl.flags.DEFINE_integer(
    name="rerank_candidates", default=20, help="Fused candidates passed to the cross-encoder."
)
rrf_k = absl.flags.DEFINE_integer(name="rrf_k", default=60, help="RRF rank constant.")
results_dir = absl.flags.DEFINE_string(
    name="results_dir", default="eval/results", help="Directory for retrieval_summary.json/.md."
)
limit = absl.flags.DEFINE_integer(
    name="limit", default=0, help="Evaluate only the first N queries (0 = all); useful for a quick smoke test."
)

RECALL_K = 5
MRR_CUTOFFS = (5, 10)
SETUP_LABELS = {
    "dense": "A. Dense (bge-small)",
    "bm25": "B. BM25",
    "hybrid": "C. Hybrid (RRF)",
    "hybrid_rerank": "D. Hybrid + cross-encoder",
}


def gold_rank(hits: collections.abc.Sequence[RetrievalHit], item: retrieval_questions.RetrievalQuestion) -> int | None:
    """Returns the 1-based rank of the first hit from the gold page, or None if absent."""
    for rank, hit in enumerate(hits, start=1):
        if hit.source == item.source and hit.page == item.page:
            return rank
    return None


def score_hits(
    hits: collections.abc.Sequence[RetrievalHit],
    item: retrieval_questions.RetrievalQuestion,
) -> dict[str, bool | int | float | None]:
    """Computes hit@5, top-1, reciprocal ranks and zero-result for one query."""
    rank = gold_rank(hits, item)
    hit_at_5 = rank is not None and rank <= RECALL_K
    return {
        "rank": rank,
        "hit_at_5": hit_at_5,
        "top1": rank == 1,
        "reciprocal_rank_at_5": 1.0 / rank if rank is not None and rank <= 5 else 0.0,
        "reciprocal_rank_at_10": 1.0 / rank if rank is not None and rank <= 10 else 0.0,
        "zero_result": not hit_at_5,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def aggregate_records(records: list[dict]) -> dict[str, float | int]:
    """Averages recall@5, MRR@5, MRR@10, top-1, zero-result and latency over records."""
    total = len(records)
    latencies = [record["latency_ms"] for record in records]
    return {
        "queries": total,
        "recall_at_5": sum(record["hit_at_5"] for record in records) / total if total else 0.0,
        "mrr_at_5": sum(record["reciprocal_rank_at_5"] for record in records) / total if total else 0.0,
        "mrr_at_10": sum(record["reciprocal_rank_at_10"] for record in records) / total if total else 0.0,
        "top1_rate": sum(record["top1"] for record in records) / total if total else 0.0,
        "zero_result_rate": sum(record["zero_result"] for record in records) / total if total else 0.0,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "mean_latency_ms": sum(latencies) / total if total else 0.0,
    }


def group_by_kind(records: list[dict]) -> dict[str, dict[str, float | int]]:
    """Aggregates records per query kind (natural / exact), preserving the known kind order."""
    grouped: dict[str, dict[str, float | int]] = {}
    for kind in retrieval_questions.KINDS:
        subset = [record for record in records if record["kind"] == kind]
        if subset:
            grouped[kind] = aggregate_records(subset)
    return grouped


def _run_setup(
    search_fn: collections.abc.Callable[[str], list[RetrievalHit]],
    loaded_questions: list[retrieval_questions.RetrievalQuestion],
) -> list[dict]:
    if not loaded_questions:
        return []
    search_fn(loaded_questions[0].question)  # Warm up caches/model paths; not timed or recorded.
    records: list[dict] = []
    for item in loaded_questions:
        started = time.perf_counter()
        hits = search_fn(item.question)
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = {
            "id": item.id,
            "kind": item.kind,
            "question": item.question,
            "source": item.source,
            "page": item.page,
            **score_hits(hits, item),
            "latency_ms": latency_ms,
            "top_hits": [{"source": hit.source, "page": hit.page, "score": round(hit.score, 6)} for hit in hits[:5]],
        }
        records.append(record)
    return records


def build_payload(
    loaded_questions: list[retrieval_questions.RetrievalQuestion],
    configs: dict[str, list[dict]],
    conditions: dict,
) -> dict:
    """Assembles the JSON payload with metadata and per-setup aggregate/kind/record results."""
    payload = {
        **conditions,
        "query_count": len(loaded_questions),
        "kind_counts": {
            kind: sum(1 for item in loaded_questions if item.kind == kind) for kind in retrieval_questions.KINDS
        },
        "configs": {},
    }
    for key, records in configs.items():
        payload["configs"][key] = {
            "label": SETUP_LABELS[key],
            "aggregate": aggregate_records(records),
            "by_kind": group_by_kind(records),
            "records": records,
        }
    return payload


def _format_summary(payload: dict) -> str:
    lines = [
        "# doc-qa retrieval benchmark summary",
        "",
        "Conditions:",
        f"- Index: `{payload['chroma_dir']}` ({payload['chunks']} chunks)",
        (
            f"- Queries: {payload['query_count']} ({payload['kind_counts']['natural']} natural, "
            f"{payload['kind_counts']['exact']} exact gold-page queries)"
        ),
        f"- Embedding model: `{payload['embedding_model']}`",
        f"- Reranker model: `{payload['reranker_model']}`",
        f"- Depth: top-{payload['depth']} returned; recall@5; MRR@5 and MRR@10; Top-1; zero-result = 1 − recall@5",
        (
            f"- Hybrid: candidate_k={payload['candidate_k']}, rerank_candidates={payload['rerank_candidates']}, "
            f"RRF k={payload['rrf_k']}"
        ),
        "- Latency: per-query wall-clock on CPU (warm-up excluded); laptop-relative, not production SLOs.",
        "",
        "## Overall",
        "",
        "| Setup | Recall@5 | MRR@5 | MRR@10 | Top-1 | Zero-result rate | p50 latency (ms) | p95 latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, config in payload["configs"].items():
        aggregate = config["aggregate"]
        lines.append(
            f"| {config['label']} | {aggregate['recall_at_5']:.2f} | {aggregate['mrr_at_5']:.3f} | "
            f"{aggregate['mrr_at_10']:.3f} | {aggregate['top1_rate']:.2f} | "
            f"{aggregate['zero_result_rate']:.2f} | {aggregate['p50_latency_ms']:.1f} | "
            f"{aggregate['p95_latency_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Breakdown by query kind",
            "",
            "| Setup | Kind | Queries | Recall@5 | MRR@5 | Top-1 | Zero-result rate | p95 latency (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, config in payload["configs"].items():
        for kind, aggregate in config["by_kind"].items():
            lines.append(
                f"| {config['label']} | {kind} | {aggregate['queries']} | {aggregate['recall_at_5']:.2f} | "
                f"{aggregate['mrr_at_5']:.3f} | {aggregate['top1_rate']:.2f} | "
                f"{aggregate['zero_result_rate']:.2f} | {aggregate['p95_latency_ms']:.1f} |"
            )
    dense_records = {record["id"]: record for record in payload["configs"]["dense"]["records"]}
    lines.extend(["", "## Query-level changes vs dense", ""])
    for key, config in payload["configs"].items():
        if key == "dense":
            continue
        gained = [
            record["id"]
            for record in config["records"]
            if record["hit_at_5"] and not dense_records[record["id"]]["hit_at_5"]
        ]
        lost = [
            record["id"]
            for record in config["records"]
            if not record["hit_at_5"] and dense_records[record["id"]]["hit_at_5"]
        ]
        lines.append(
            f"- {config['label']}: +{len(gained)} gained ({', '.join(gained) or 'none'}); "
            f"-{len(lost)} lost ({', '.join(lost) or 'none'})"
        )
    return "\n".join(lines) + "\n"


def _write_outputs(directory: pathlib.Path, payload: dict) -> tuple[pathlib.Path, pathlib.Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "retrieval_summary.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    markdown_path = directory / "retrieval_summary.md"
    markdown_path.write_text(_format_summary(payload))
    return json_path, markdown_path


def main(argv: list[str]) -> None:
    """Runs all four retrieval setups on the benchmark queries and writes summary + raw JSON."""
    del argv  # Unused.
    loaded_questions = retrieval_questions.load_retrieval_questions(pathlib.Path(questions_path.value))
    if limit.value > 0:
        loaded_questions = loaded_questions[: limit.value]
    chunk_store = store.ChunkStore(pathlib.Path(chroma_dir.value))
    chunks = chunk_store.all_chunks()
    if not chunks:
        raise absl.app.UsageError(f"Index {chroma_dir.value} has no chunks; build the index first")
    text_embedder = embedder_module.Embedder(embedding_model.value)
    dense_retriever = retrieve.Retriever(text_embedder, chunk_store)
    lexical_retriever = bm25.BM25Retriever(chunks)
    hybrid_retriever = hybrid_module.HybridRetriever(
        dense_retriever,
        lexical_retriever,
        candidate_k=candidate_k.value,
        rerank_candidates=rerank_candidates.value,
        rrf_k=rrf_k.value,
    )
    reranker = rerank.CrossEncoderReranker(reranker_model.value)
    rerank_retriever = hybrid_module.HybridRetriever(
        dense_retriever,
        lexical_retriever,
        reranker=reranker,
        candidate_k=candidate_k.value,
        rerank_candidates=rerank_candidates.value,
        rrf_k=rrf_k.value,
    )
    search_fns = {
        "dense": lambda question: dense_retriever.retrieve(question, k=depth.value),
        "bm25": lambda question: lexical_retriever.retrieve(question, k=depth.value),
        "hybrid": lambda question: hybrid_retriever.retrieve(question, k=depth.value),
        "hybrid_rerank": lambda question: rerank_retriever.retrieve(question, k=depth.value),
    }
    configs: dict[str, list[dict]] = {}
    for key, search_fn in search_fns.items():
        absl.logging.info("Running setup %s on %d queries", key, len(loaded_questions))
        configs[key] = _run_setup(search_fn, loaded_questions)
    conditions = {
        "chroma_dir": chroma_dir.value,
        "chunks": len(chunks),
        "embedding_model": text_embedder.model_name,
        "reranker_model": reranker.model_name,
        "depth": depth.value,
        "candidate_k": candidate_k.value,
        "rerank_candidates": rerank_candidates.value,
        "rrf_k": rrf_k.value,
    }
    payload = build_payload(loaded_questions, configs, conditions)
    json_path, markdown_path = _write_outputs(pathlib.Path(results_dir.value), payload)
    for key, config in payload["configs"].items():
        aggregate = config["aggregate"]
        absl.logging.info(
            "%-14s recall@5=%.2f mrr@5=%.3f mrr@10=%.3f top1=%.2f p50=%.1fms p95=%.1fms",
            config["label"],
            aggregate["recall_at_5"],
            aggregate["mrr_at_5"],
            aggregate["mrr_at_10"],
            aggregate["top1_rate"],
            aggregate["p50_latency_ms"],
            aggregate["p95_latency_ms"],
        )
    absl.logging.info("Wrote %s and %s", json_path, markdown_path)


if __name__ == "__main__":
    absl.app.run(main)
