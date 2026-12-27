"""End-to-end tests for the 2-pass ingestion pipeline and deduplication."""

from __future__ import annotations

from datetime import datetime, timezone

from src.db.repository import InMemoryRepository
from src.models.domain import (
    NicheConfig,
    Platform,
    ScanRunStatus,
    TargetType,
    VideoStatus,
    WatchTarget,
)
from src.pipeline.ingestion import run_niche_scan
from src.scrapers.fixture_adapter import FixtureScraperAdapter
from tests.conftest import RAW_FIXTURES_DIR, TEST_FIXTURES_DIR


def test_two_pass_only_enriches_pass1_survivors_and_caches_creators(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=None,
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )
    repo = InMemoryRepository()
    targets = [
        WatchTarget(
            id=1,
            niche_id=target_niche.id,
            platform=Platform.INSTAGRAM,
            target_type=TargetType.HASHTAG,
            query_value="aiautomation",
        )
    ]

    summary = run_niche_scan(
        target_niche,
        targets,
        adapter,
        repo,
        reference_time=reference_time,
    )

    # Fixture has 3 Video reels (+1 skipped Sidecar):
    # - 5001001001001: 145k views (survivor, clean outlier)
    # - 5001001001002: 12k views (< 50k min_views -> dropped in Pass 1!)
    # - 5001001001003: 180k views (survivor, same creator ig_creator_small_1, paidPartnership=True -> noise)
    assert summary.status == ScanRunStatus.COMPLETED
    assert summary.items_scraped_pass1 == 3
    assert summary.items_enriched_pass2 == 2
    assert summary.outliers_flagged == 1
    assert summary.videos_inserted == 2
    assert summary.videos_updated == 0

    # Pass 2 MUST NOT have been called for below-floor creator `ig_creator_small_2`,
    # and MUST be called only ONCE for `ig_creator_small_1` (cached across both videos).
    assert adapter.pass2_calls == 1
    assert adapter.pass2_creator_ids == [(Platform.INSTAGRAM, "ig_creator_small_1")]

    stored_clean = repo.videos[(Platform.INSTAGRAM, "5001001001001")]["record"]
    stored_spon = repo.videos[(Platform.INSTAGRAM, "5001001001003")]["record"]
    assert stored_clean.status == VideoStatus.OUTLIER
    assert stored_clean.recommended_play is None  # Left NULL until Phase 2 LLM analysis
    assert stored_spon.status == VideoStatus.NOISE
    assert stored_spon.is_ad_suspect is True


def test_duplicate_platform_video_id_ingestion_is_idempotent(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=RAW_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )
    repo = InMemoryRepository()
    targets = [
        WatchTarget(
            id=1,
            niche_id=target_niche.id,
            platform=Platform.TIKTOK,
            target_type=TargetType.HASHTAG,
            query_value="fyp",
        ),
        WatchTarget(
            id=2,
            niche_id=target_niche.id,
            platform=Platform.INSTAGRAM,
            target_type=TargetType.HASHTAG,
            query_value="aiautomation",
        ),
    ]

    first_run = run_niche_scan(
        target_niche,
        targets,
        adapter,
        repo,
        reference_time=reference_time,
    )
    total_videos_after_first = len(repo.videos)
    total_creators_after_first = len(repo.creators)
    assert total_videos_after_first > 0
    assert first_run.videos_inserted == total_videos_after_first
    assert first_run.videos_updated == 0

    # Re-ingesting the exact same `(platform, video_id)` payloads must update in place
    second_run = run_niche_scan(
        target_niche,
        targets,
        adapter,
        repo,
        reference_time=reference_time,
    )
    assert len(repo.videos) == total_videos_after_first
    assert len(repo.creators) == total_creators_after_first
    assert second_run.videos_inserted == 0
    assert second_run.videos_updated == total_videos_after_first
    assert len(repo.scan_runs) == 2


def test_real_tiktok_fixture_strictly_respects_pass1_survivor_cutoff(
    target_niche: NicheConfig,
) -> None:
    ref = datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=RAW_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path=None,
        reference_time=ref,
    )
    repo = InMemoryRepository()
    target = WatchTarget(
        id=10,
        niche_id=target_niche.id,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="fyp",
    )

    summary = run_niche_scan(
        target_niche,
        [target],
        adapter,
        repo,
        reference_time=ref,
    )
    assert summary.items_scraped_pass1 > summary.items_enriched_pass2
    assert summary.items_enriched_pass2 == len(repo.videos)
    # Every stored video survived Pass 1 (>= min_views)
    assert all(
        entry["record"].views >= target_niche.min_views
        for entry in repo.videos.values()
    )
