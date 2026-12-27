"""Shared deterministic fixtures for Phase 1 tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.models.domain import (
    CreatorProfileSnapshot,
    NicheConfig,
    Platform,
    PoolType,
    RawCandidateVideo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_FIXTURES_DIR = REPO_ROOT / "fixtures"
TEST_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
MIGRATIONS_DIR = REPO_ROOT / "migrations"


@pytest.fixture
def reference_time() -> datetime:
    return datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def target_niche() -> NicheConfig:
    return NicheConfig(
        id=1,
        slug="ai-automation-target",
        name="AI Automation (Target)",
        pool_type=PoolType.TARGET,
        min_views=50_000,
        follower_min=1_000,
        follower_max=50_000,
        niche_median_views=15_000,
        recency_days=14,
        min_arbitrage_ratio=5.0,
        min_engagement_rate=0.005,
        active=True,
    )


@pytest.fixture
def donor_niche() -> NicheConfig:
    return NicheConfig(
        id=2,
        slug="viral-entertainment-donor",
        name="Viral Entertainment (Donor)",
        pool_type=PoolType.DONOR,
        min_views=250_000,
        follower_min=5_000,
        follower_max=200_000,
        niche_median_views=100_000,
        recency_days=14,
        min_arbitrage_ratio=8.0,
        min_engagement_rate=0.005,
        active=True,
    )


def make_candidate_video(
    *,
    platform: Platform = Platform.TIKTOK,
    video_id: str = "vid-1",
    creator_id: str = "creator-1",
    creator_handle: str = "small_creator",
    creator_follower_count: int | None = 5_000,
    views: int = 100_000,
    likes: int = 8_000,
    comments: int = 400,
    shares: int | None = 300,
    shares_available: bool = True,
    posted_at: datetime | None = None,
    raw_url: str = "https://www.tiktok.com/@small_creator/video/vid-1",
    is_sponsored: bool = False,
) -> RawCandidateVideo:
    return RawCandidateVideo(
        platform=platform,
        video_id=video_id,
        creator_id=creator_id,
        creator_handle=creator_handle,
        creator_follower_count=creator_follower_count,
        views=views,
        likes=likes,
        comments=comments,
        shares=shares,
        shares_available=shares_available,
        posted_at=posted_at or datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc),
        raw_url=raw_url,
        caption="test caption",
        hashtags=("ai", "automation"),
        is_sponsored=is_sponsored,
    )


def make_creator_profile(
    *,
    platform: Platform = Platform.TIKTOK,
    creator_id: str = "creator-1",
    handle: str = "small_creator",
    follower_count: int = 5_000,
    recent_views: tuple[int, ...] = (
        1_200,
        1_500,
        1_800,
        2_000,
        2_200,
        2_500,
        2_800,
        3_000,
        3_200,
        3_500,
        90_000,
        120_000,
    ),
    fetched_at: datetime | None = None,
) -> CreatorProfileSnapshot:
    return CreatorProfileSnapshot(
        platform=platform,
        creator_id=creator_id,
        handle=handle,
        follower_count=follower_count,
        recent_views=recent_views,
        fetched_at=fetched_at or datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc),
    )
