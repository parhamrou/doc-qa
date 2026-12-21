"""Compares chunk sizes end to end on the evaluation questions and writes a summary report."""

import dataclasses
import json
import math
import os
import pathlib
import time

import absl.app
import absl.flags
import absl.logging
from dotenv import load_dotenv

from docqa import config
from docqa.answering import answer, prompt, retrieve
from docqa.evaluation import judge, questions, refusal_metrics
from docqa.index import builder, store
from docqa.index import embedder as embedder_module
from docqa.llm import factory, retry
from docqa.retrieval import rerank

questions_path = absl.flags.DEFINE_string(
    name="questions", default="eval/questions.json", help="Path to the evaluation questions JSON."
)
corpus_dir = absl.flags.DEFINE_string(name="corpus_dir", default="data/corpus", help="Directory with corpus PDFs.")
index_root = absl.flags.DEFINE_string(
    name="index_root", default="data/eval", help="Directory where per-size Chroma indexes are built."
)
results_dir = absl.flags.DEFINE_string(
    name="results_dir", default="eval/results", help="Directory for runs.json and summary.md."
)
sizes = absl.flags.DEFINE_string(
    name="sizes",
    default="300,400,500",
    help="Comma-separated chunk sizes to compare (must fit the embedding model limit).",
)
overlap_ratio = absl.flags.DEFINE_float(name="overlap_ratio", default=0.15, help="Overlap as a fraction of chunk size.")
k = absl.flags.DEFINE_integer(name="k", default=4, help="Chunks retrieved per question.")
max_context_tokens = absl.flags.DEFINE_integer(
    name="max_context_tokens", default=2000, help="Token budget for the context block."
)
max_output_tokens = absl.flags.DEFINE_integer(
    name="max_output_tokens", default=512, help="Maximum tokens in a generated answer."
)
model = absl.flags.DEFINE_string(name="model", default=embedder_module.MODEL_NAME, help="Embedding model name.")
limit = absl.flags.DEFINE_integer(
    name="limit", default=0, help="Evaluate only the first N questions (0 = all); useful for a quick smoke test."
)
request_delay_seconds = absl.flags.DEFINE_float(
    name="request_delay_seconds", default=2.0, help="Pause between questions to stay under free-tier rate limits."
)
retrieval_mode = absl.flags.DEFINE_string(
    name="retrieval_mode",
    default=None,
    help="dense, hybrid or hybrid_rerank; defaults to RETRIEVAL_MODE or the project default.",
)
fixed_threshold = absl.flags.DEFINE_float(
    name="fixed_threshold",
    default=None,
    help="Skip calibration and use this score threshold (required when evaluating a held-out question file).",
)


@dataclasses.dataclass(frozen=True)
class SizeSpec:
    chunk_size: int
    overlap: int


def _parse_sizes(raw: str, ratio: float) -> list[SizeSpec]:
    if not 0 <= ratio < 1:
        raise ValueError("overlap_ratio must be in [0, 1)")
    sizes_parsed = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not sizes_parsed:
        raise ValueError("At least one chunk size is required")
    specs: list[SizeSpec] = []
    for size in sizes_parsed:
        if size <= 0:
            raise ValueError(f"Chunk size must be positive, got {size}")
        overlap = round(size * ratio)
        if overlap >= size:
            raise ValueError(f"Overlap {overlap} must be smaller than chunk size {size}")
        specs.append(SizeSpec(chunk_size=size, overlap=overlap))
    return specs


def _index_ready(index_dir: pathlib.Path, model_name: str, spec: SizeSpec) -> bool:
    config_path = index_dir / "config.json"
    if not config_path.exists():
        return False
    config = json.loads(config_path.read_text())
    return (
        config.get("embedding_model") == model_name
        and config.get("chunk_size_tokens") == spec.chunk_size
        and config.get("overlap_tokens") == spec.overlap
    )


def _ensure_index(
    source_dir: pathlib.Path,
    index_dir: pathlib.Path,
    text_embedder: embedder_module.SupportsEmbedding,
    spec: SizeSpec,
) -> int:
    if _index_ready(index_dir, text_embedder.model_name, spec):
        absl.logging.info("Reusing index %s (chunk_size=%d, overlap=%d)", index_dir, spec.chunk_size, spec.overlap)
    else:
        absl.logging.info("Building index %s (chunk_size=%d, overlap=%d)", index_dir, spec.chunk_size, spec.overlap)
        builder.build_index(
            source_dir,
            index_dir,
            text_embedder,
            chunk_size_tokens=spec.chunk_size,
            overlap_tokens=spec.overlap,
        )
    return store.ChunkStore(index_dir).count()


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _aggregate(records: list[dict]) -> dict:
    answerable = [record for record in records if record["answerable"]]
    unanswerable = [record for record in records if not record["answerable"]]
    answered = [record for record in answerable if not record["refused"]]
    judged = [
        record["judge"]
        for record in answered
        if isinstance(record.get("judge"), dict) and "faithfulness" in record["judge"]
    ]
    latencies = [record["latency"]["total_seconds"] for record in answered]
    llm_latencies = [record["latency"]["llm_seconds"] for record in answered]
    tokens_in = [record["tokens"]["input"] for record in answered]
    tokens_out = [record["tokens"]["output"] for record in answered]
    valid_citations = sum(len(record["citations"]) for record in answered)
    invalid_citations = sum(len(record["invalid_citations"]) for record in answered)
    uncited_answers = sum(1 for record in answered if not record["citations"] and not record["invalid_citations"])
    return {
        "answerable_total": len(answerable),
        "unanswerable_total": len(unanswerable),
        "answered_answerable": len(answered),
        "false_refusals": len(answerable) - len(answered),
        "gate_false_refusals": sum(1 for record in answerable if record["gate_refused"]),
        "model_refusals_answerable": sum(
            1 for record in answerable if record["refused"] and not record["gate_refused"]
        ),
        "out_of_scope_refused": sum(1 for record in unanswerable if record["refused"]),
        "out_of_scope_gate_refused": sum(1 for record in unanswerable if record["gate_refused"]),
        "out_of_scope_model_refused": sum(
            1 for record in unanswerable if record["refused"] and not record["gate_refused"]
        ),
        "hit_at_k_rate": (
            sum(1 for record in answerable if record["hit_at_k"]) / len(answerable) if answerable else 0.0
        ),
        "top1_rate": (
            sum(1 for record in answerable if record["top1_correct"]) / len(answerable) if answerable else 0.0
        ),
        "judged_count": len(judged),
        "judge_errors": sum(
            1 for record in answered if isinstance(record.get("judge"), dict) and "error" in record["judge"]
        ),
        "faithfulness_mean": (sum(item["faithfulness"] for item in judged) / len(judged) if judged else 0.0),
        "answer_relevance_mean": (sum(item["answer_relevance"] for item in judged) / len(judged) if judged else 0.0),
        "correctness_mean": (sum(item["correctness"] for item in judged) / len(judged) if judged else 0.0),
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "uncited_answers": uncited_answers,
        "mean_total_latency_seconds": sum(latencies) / len(latencies) if latencies else 0.0,
        "p95_total_latency_seconds": _percentile(latencies, 0.95),
        "mean_llm_latency_seconds": sum(llm_latencies) / len(llm_latencies) if llm_latencies else 0.0,
        "mean_input_tokens": sum(tokens_in) / len(tokens_in) if tokens_in else 0.0,
        "mean_output_tokens": sum(tokens_out) / len(tokens_out) if tokens_out else 0.0,
        "mean_cost_usd": sum(record["cost_usd"] for record in records) / len(records) if records else 0.0,
    }


def _evaluate_question(
    item: questions.EvalQuestion,
    retriever: retrieve.Retriever,
    answerer: answer.Answerer,
    judge_client: judge.Judge,
    k_chunks: int,
) -> dict:
    retrieval = refusal_metrics.score_question(retriever, item, k_chunks)
    result = answerer.answer(item.question)
    model_refused = result.answer.strip() == prompt.REFUSAL
    refused = result.refused or model_refused
    refusal_reason = result.refusal_reason or ("model" if model_refused else None)
    judge_entry: dict | None = None
    if item.answerable and not refused:
        try:
            score = judge_client.score(item, result)
            judge_entry = {
                "faithfulness": score.faithfulness,
                "answer_relevance": score.answer_relevance,
                "correctness": score.correctness,
                "reason": score.reason,
            }
        except (ValueError, TypeError) as error:  # Keep the evaluation running if one judge response is malformed.
            judge_entry = {"error": f"{type(error).__name__}: {error}"}
    top1_correct = bool(item.answerable and retrieval.top1_source == item.source and retrieval.top1_page == item.page)
    return {
        "id": item.id,
        "question": item.question,
        "answerable": item.answerable,
        "hit_at_k": retrieval.hit_at_k,
        "top1_correct": top1_correct,
        "top1_score": retrieval.top1_score,
        "top1_source": retrieval.top1_source,
        "top1_page": retrieval.top1_page,
        "gate_refused": result.refused,
        "refused": refused,
        "refusal_reason": refusal_reason,
        "answer": result.answer,
        "citations": [{"source": citation.source, "page": citation.page} for citation in result.citations],
        "invalid_citations": [
            {"source": citation.source, "page": citation.page} for citation in result.invalid_citations
        ],
        "used": [
            {"source": chunk.source, "page": chunk.page, "index": chunk.index, "score": chunk.score}
            for chunk in result.used
        ],
        "judge": judge_entry,
        "latency": {
            "total_seconds": result.total_latency_seconds,
            "llm_seconds": result.llm_latency_seconds,
        },
        "tokens": {"input": result.input_tokens, "output": result.output_tokens},
        "cost_usd": result.cost_usd,
    }


def _write_results(directory: pathlib.Path, payload: dict) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "runs.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _recommend(payload: dict) -> str:
    def key(item: tuple[str, dict]) -> tuple[float, float, float, int, float, float]:
        aggregate = item[1]["aggregate"]
        return (
            aggregate["hit_at_k_rate"],
            aggregate["faithfulness_mean"],
            aggregate["answer_relevance_mean"],
            -aggregate["false_refusals"],
            -aggregate["mean_input_tokens"],
            -aggregate["mean_total_latency_seconds"],
        )

    return max(payload["configs"].items(), key=key)[0]


def _format_summary(payload: dict) -> str:
    lines = [
        "# doc-qa evaluation summary",
        "",
        "Conditions:",
        f"- Embedding model: `{payload['embedding_model']}`",
        f"- Retrieval mode: `{payload['retrieval_mode']}`",
        f"- Chat/judge model: `{payload['judge_model']}` (provider `{payload['provider']}`), judge temperature 0",
        (
            f"- Questions: {payload['questions_total']} total ({payload['answerable_total']} answerable, "
            f"{payload['unanswerable_total']} out-of-scope); retrieval k={payload['k']}; "
            f"context budget={payload['max_context_tokens']} tokens"
        ),
        (
            "- Refusal thresholds calibrated on this same small dev set (see README caveats); "
            "latency and costs are for answered queries unless noted."
            if payload.get("threshold_source") == "calibrated"
            else f"- Refusal threshold fixed at {payload['fixed_threshold']} (not calibrated on these questions); "
            "latency and costs are for answered queries unless noted."
        ),
        "",
        (
            "| Chunk size | Overlap | Chunks | Threshold | hit@k | Top-1 | Refused answerable (gate+model) | "
            "Refused OOS (gate+model) | Faithfulness | Answer relevance | Correctness | Citations valid/invalid | "
            "Latency mean/p95 (s) | Tokens in/out | Cost/query |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size in sorted(payload["configs"], key=int):
        config = payload["configs"][size]
        aggregate = config["aggregate"]
        lines.append(
            f"| {size} | {config['overlap']} | {config['chunks']} | {config['threshold']:.3f} | "
            f"{aggregate['hit_at_k_rate']:.2f} | {aggregate['top1_rate']:.2f} | "
            f"{aggregate['false_refusals']}/{aggregate['answerable_total']} "
            f"({aggregate['gate_false_refusals']}+{aggregate['model_refusals_answerable']}) | "
            f"{aggregate['out_of_scope_refused']}/{aggregate['unanswerable_total']} "
            f"({aggregate['out_of_scope_gate_refused']}+{aggregate['out_of_scope_model_refused']}) | "
            f"{aggregate['faithfulness_mean']:.2f} | {aggregate['answer_relevance_mean']:.2f} | "
            f"{aggregate['correctness_mean']:.2f} | "
            f"{aggregate['valid_citations']}/{aggregate['invalid_citations']} | "
            f"{aggregate['mean_total_latency_seconds']:.2f} / {aggregate['p95_total_latency_seconds']:.2f} | "
            f"{aggregate['mean_input_tokens']:.0f}/{aggregate['mean_output_tokens']:.0f} | "
            f"${aggregate['mean_cost_usd']:.6f} |"
        )
    lines.extend(
        [
            "",
            (
                "Suggested chunk size by (hit@k, faithfulness, relevance, fewer false refusals): "
                f"**{_recommend(payload)} tokens**."
            ),
            "",
        ]
    )
    for size in sorted(payload["configs"], key=int):
        aggregate = payload["configs"][size]["aggregate"]
        lines.append(
            f"- {size} tokens: judged {aggregate['judged_count']}/{aggregate['answered_answerable']} answered "
            f"answerable questions, judge errors {aggregate['judge_errors']}, uncited answers "
            f"{aggregate['uncited_answers']}, gate refusals {aggregate['gate_false_refusals']} answerable / "
            f"{aggregate['out_of_scope_gate_refused']} OOS, model refusals "
            f"{aggregate['model_refusals_answerable']} answerable / "
            f"{aggregate['out_of_scope_model_refused']} OOS, mean LLM latency "
            f"{aggregate['mean_llm_latency_seconds']:.2f}s."
        )
    return "\n".join(lines) + "\n"


def _write_summary(directory: pathlib.Path, payload: dict) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "summary.md"
    path.write_text(_format_summary(payload))
    return path


def main(argv: list[str]) -> None:
    """Builds/loads each chunk-size index, answers and judges every question, writes results and summary."""
    del argv  # Unused.
    load_dotenv()
    try:
        chat_model = retry.RetryingChatModel(
            factory.create_chat_model(),
            max_attempts=6,
            base_delay_seconds=5.0,
        )
    except ValueError as error:
        raise absl.app.UsageError(str(error)) from error
    text_embedder = embedder_module.Embedder(model.value)
    judge_client = judge.Judge(chat_model)
    mode = config.resolve_retrieval_mode(retrieval_mode.value or os.environ.get("RETRIEVAL_MODE"))
    shared_reranker = rerank.CrossEncoderReranker() if mode == retrieve.HYBRID_RERANK_MODE else None
    loaded_questions = questions.load_questions(pathlib.Path(questions_path.value))
    if limit.value > 0:
        loaded_questions = loaded_questions[: limit.value]
    specs = _parse_sizes(sizes.value, overlap_ratio.value)
    payload: dict = {
        "embedding_model": text_embedder.model_name,
        "retrieval_mode": mode,
        "threshold_source": "calibrated" if fixed_threshold.value is None else "fixed",
        "fixed_threshold": fixed_threshold.value,
        "provider": chat_model.provider,
        "judge_model": chat_model.model,
        "k": k.value,
        "max_context_tokens": max_context_tokens.value,
        "questions_total": len(loaded_questions),
        "answerable_total": sum(1 for item in loaded_questions if item.answerable),
        "unanswerable_total": sum(1 for item in loaded_questions if not item.answerable),
        "configs": {},
    }
    source_dir = pathlib.Path(corpus_dir.value)
    results_root = pathlib.Path(index_root.value)
    results_path = pathlib.Path(results_dir.value)
    for spec in specs:
        index_dir = results_root / f"chroma_{spec.chunk_size}"
        chunk_count = _ensure_index(source_dir, index_dir, text_embedder, spec)
        retriever = retrieve.create_retriever(
            mode,
            text_embedder,
            store.ChunkStore(index_dir),
            reranker=shared_reranker,
        )
        scores = [refusal_metrics.score_question(retriever, item, k.value) for item in loaded_questions]
        if fixed_threshold.value is not None:
            best = refusal_metrics.threshold_metrics(scores, fixed_threshold.value)
        else:
            metrics_list = refusal_metrics.sweep(scores, list(config.DEFAULT_THRESHOLD_GRIDS[mode]))
            best = refusal_metrics.choose_threshold(metrics_list)
        answerer = answer.Answerer(
            retriever,
            chat_model,
            k=k.value,
            max_context_tokens=max_context_tokens.value,
            max_output_tokens=max_output_tokens.value,
            score_threshold=best.threshold,
        )
        records: list[dict] = []
        config_payload = {
            "overlap": spec.overlap,
            "chunks": chunk_count,
            "threshold": best.threshold,
            "threshold_metrics": dataclasses.asdict(best),
            "aggregate": {},
            "records": records,
        }
        payload["configs"][str(spec.chunk_size)] = config_payload
        for index, item in enumerate(loaded_questions, start=1):
            record = _evaluate_question(item, retriever, answerer, judge_client, k.value)
            records.append(record)
            config_payload["aggregate"] = _aggregate(records)
            _write_results(results_path, payload)
            absl.logging.info(
                "[size %d %d/%d] %s refused=%s score=%s judge=%s",
                spec.chunk_size,
                index,
                len(loaded_questions),
                item.id,
                record["refused"],
                f"{record['top1_score']:.4f}" if record["top1_score"] is not None else "none",
                record["judge"],
            )
            if request_delay_seconds.value > 0 and index < len(loaded_questions):
                time.sleep(request_delay_seconds.value)
        aggregate = _aggregate(records)
        config_payload["aggregate"] = aggregate
        _write_results(results_path, payload)
        absl.logging.info(
            "Size %d done: hit@%d=%.2f false_refusals=%d/%d out_of_scope_refused=%d/%d",
            spec.chunk_size,
            k.value,
            aggregate["hit_at_k_rate"],
            aggregate["false_refusals"],
            aggregate["answerable_total"],
            aggregate["out_of_scope_refused"],
            aggregate["unanswerable_total"],
        )
    summary_path = _write_summary(results_path, payload)
    absl.logging.info("Wrote %s and suggested chunk size %s", summary_path, _recommend(payload))


if __name__ == "__main__":
    absl.app.run(main)
