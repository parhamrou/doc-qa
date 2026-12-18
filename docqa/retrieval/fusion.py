"""Reciprocal Rank Fusion of ranked retrieval lists."""

import collections.abc
import dataclasses

from docqa.retrieval.base import RetrievalHit


def reciprocal_rank_fusion(
    ranked_lists: collections.abc.Sequence[collections.abc.Sequence[RetrievalHit]],
    k: int = 60,
) -> list[RetrievalHit]:
    """Fuses rankings by summing 1/(k + rank) per list, using only ranks (1-based)."""
    if k <= 0:
        raise ValueError("k must be positive")
    fused_scores: dict[tuple[str, int, int], float] = {}
    representatives: dict[tuple[str, int, int], RetrievalHit] = {}
    for hits in ranked_lists:
        seen_in_list: set[tuple[str, int, int]] = set()
        rank = 0
        for hit in hits:
            key = hit.key
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            rank += 1
            representatives.setdefault(key, hit)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered_keys = sorted(fused_scores, key=lambda key: -fused_scores[key])
    return [dataclasses.replace(representatives[key], score=fused_scores[key]) for key in ordered_keys]
