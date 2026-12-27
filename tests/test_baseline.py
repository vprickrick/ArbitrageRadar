"""Unit tests for `compute_creator_baseline`."""

from __future__ import annotations

import pytest

from src.scoring.baseline import compute_creator_baseline


def test_baseline_10_to_15_posts_drops_top_2_outliers() -> None:
    recent_views = [
        500,
        600,
        700,
        800,
        900,
        1_000,
        1_100,
        1_200,
        1_300,
        1_400,
        500_000,
        1_000_000,
    ]
    result = compute_creator_baseline(recent_views)
    assert result.median_recent_views == 950
    assert result.sample_size == 12
    assert result.excluded_outliers == 2
    assert result.low_sample_baseline is False


def test_baseline_exactly_5_posts_drops_top_2_outliers() -> None:
    result = compute_creator_baseline([90_000, 200, 50_000, 100, 300])
    assert result.median_recent_views == 200
    assert result.sample_size == 5
    assert result.excluded_outliers == 2
    assert result.low_sample_baseline is False


def test_baseline_under_5_posts_keeps_all_and_flags_low_sample() -> None:
    result = compute_creator_baseline([100, 400, 50_000])
    assert result.median_recent_views == 400
    assert result.sample_size == 3
    assert result.excluded_outliers == 0
    assert result.low_sample_baseline is True


def test_baseline_single_post_flags_low_sample() -> None:
    result = compute_creator_baseline([7_500])
    assert result.median_recent_views == 7_500
    assert result.sample_size == 1
    assert result.excluded_outliers == 0
    assert result.low_sample_baseline is True


def test_baseline_empty_posts() -> None:
    result = compute_creator_baseline([])
    assert result.median_recent_views == 0
    assert result.sample_size == 0
    assert result.excluded_outliers == 0
    assert result.low_sample_baseline is True


def test_baseline_caps_window_at_15_posts() -> None:
    # First 15 posts are small; posts 16..20 are massive and should not enter the 15-post window.
    views = [1_000] * 13 + [50_000, 60_000] + [9_999_999] * 5
    result = compute_creator_baseline(views)
    assert result.sample_size == 15
    assert result.excluded_outliers == 2
    assert result.median_recent_views == 1_000
    assert result.low_sample_baseline is False


def test_baseline_rejects_negative_views() -> None:
    with pytest.raises(ValueError, match="negative"):
        compute_creator_baseline([1_000, -5, 2_000])


def test_baseline_excludes_none_static_posts_and_flags_low_sample() -> None:
    # 7 posts total, but 4 are static images/carousels (None) -> only 3 video posts remain (< 5)
    mixed_posts = [None, 12_000, None, 8_000, None, None, 25_000]
    result = compute_creator_baseline(mixed_posts)
    assert result.sample_size == 3
    assert result.excluded_outliers == 0
    assert result.median_recent_views == 12_000
    assert result.low_sample_baseline is True
