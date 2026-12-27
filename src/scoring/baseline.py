"""Deterministic outlier-trimmed creator view baseline calculation."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from src.models.domain import BaselineResult


def compute_creator_baseline(
    recent_views: Sequence[int | None],
    *,
    max_posts: int = 15,
) -> BaselineResult:
    """Compute a creator's median recent views over their last 10–15 video posts.

    Rules (from `.agents/rules/db-and-scoring.md`):
    - Exclude `None` entries (non-video/static posts without play or view counts).
    - Reject negative view counts loudly.
    - Cap the input window to the most recent `max_posts` video posts (default 15).
    - When `len(sample) >= 5`, exclude the top 2 highest-view outliers before
      taking the median (`low_sample_baseline = False`).
    - When `len(sample) < 5`, take the median of all available video posts without
      dropping outliers and flag `low_sample_baseline = True`.
    """
    if max_posts < 1:
        raise ValueError("max_posts must be >= 1")

    video_views: list[int] = []
    for value in recent_views:
        if value is None:
            continue
        if isinstance(value, bool) or value < 0:
            raise ValueError(f"recent_views cannot contain negative values (got {value})")
        video_views.append(value)

    sample = video_views[:max_posts]

    sample_size = len(sample)
    if sample_size == 0:
        return BaselineResult(
            median_recent_views=0,
            sample_size=0,
            excluded_outliers=0,
            low_sample_baseline=True,
        )

    if sample_size < 5:
        median_val = int(round(statistics.median(sample)))
        return BaselineResult(
            median_recent_views=median_val,
            sample_size=sample_size,
            excluded_outliers=0,
            low_sample_baseline=True,
        )

    trimmed = sorted(sample)[:-2]
    median_val = int(round(statistics.median(trimmed)))
    return BaselineResult(
        median_recent_views=median_val,
        sample_size=sample_size,
        excluded_outliers=2,
        low_sample_baseline=False,
    )
