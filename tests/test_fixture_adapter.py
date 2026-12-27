"""Unit tests for offline `FixtureScraperAdapter` Pass-1 and Pass-2 behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.models.domain import Platform, TargetType, WatchTarget
from src.scrapers.fixture_adapter import (
    CreatorBaselineNotFoundError,
    FixtureScraperAdapter,
)
from tests.conftest import RAW_FIXTURES_DIR, TEST_FIXTURES_DIR


def test_pass1_filters_by_hashtag_and_recency(reference_time: datetime) -> None:
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=RAW_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path=RAW_FIXTURES_DIR / "instagram_sample.json",
        reference_time=reference_time,
    )
    assert adapter.skipped_non_video_count == 1  # real IG Sidecar skipped

    target = WatchTarget(
        id=1,
        niche_id=1,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="fyp",
    )
    since_14d = reference_time - timedelta(days=14)
    recent = adapter.fetch_candidates(target, since=since_14d)
    assert len(recent) > 0
    assert all(c.posted_at >= since_14d for c in recent)

    # Known old item from 2024-09-03 (`7410527324979858731`) is excluded by 14d cutoff
    recent_ids = {c.video_id for c in recent}
    assert "7410527324979858731" not in recent_ids


def test_pass1_target_types_sound_creator_and_keyword(reference_time: datetime) -> None:
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=RAW_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )
    since = datetime(2020, 1, 1, tzinfo=timezone.utc)

    creator_target = WatchTarget(
        id=2,
        niche_id=1,
        platform=Platform.TIKTOK,
        target_type=TargetType.CREATOR,
        query_value="@blu_the_blep",
    )
    by_creator = adapter.fetch_candidates(creator_target, since=since)
    assert [c.video_id for c in by_creator] == ["7722174002285890855"]

    sound_target = WatchTarget(
        id=3,
        niche_id=1,
        platform=Platform.INSTAGRAM,
        target_type=TargetType.SOUND,
        query_value="ig_audio_9001",
    )
    by_sound = adapter.fetch_candidates(sound_target, since=since)
    assert [c.video_id for c in by_sound] == ["5001001001001"]


def test_pass2_explicit_baseline_and_tiktok_fallback(reference_time: datetime) -> None:
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=RAW_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )

    # Explicit Pass-2 baseline for Instagram creator (slices to limit)
    ig_profile = adapter.fetch_creator_baseline(
        Platform.INSTAGRAM,
        "ig_creator_small_1",
        limit=10,
    )
    assert ig_profile.follower_count == 8_500
    assert len(ig_profile.recent_views) == 10

    # Fallback aggregation from TikTok post fixture (multi-post creator `15709865` has 3 posts)
    tt_profile = adapter.fetch_creator_baseline(Platform.TIKTOK, "15709865", limit=15)
    assert tt_profile.creator_id == "15709865"
    assert len(tt_profile.recent_views) == 3

    # Missing creator fails loudly
    with pytest.raises(CreatorBaselineNotFoundError):
        adapter.fetch_creator_baseline(Platform.INSTAGRAM, "nonexistent_creator")
