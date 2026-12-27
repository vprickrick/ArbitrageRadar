"""Unit tests for post-batch `format_snapshots` updater and market stage transitions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.analyzer.snapshots import recompute_format_snapshots
from src.db.repository import InMemoryRepository
from src.models.domain import (
    BarrierToEntry,
    FormatSnapshotRecord,
    MarketStage,
    NicheConfig,
    Platform,
    ScoredVideoRecord,
    VideoStatus,
)


def _seed_analyzed_video(
    repo: InMemoryRepository,
    *,
    video_id: str,
    creator_fk: int,
    niche_id: int,
    format_id: int,
    views: int,
    posted_at: datetime,
    status: VideoStatus = VideoStatus.ANALYZED,
    is_ad_suspect: bool = False,
) -> int:
    pk, _ = repo.upsert_video(
        ScoredVideoRecord(
            platform=Platform.TIKTOK,
            video_id=video_id,
            creator_fk=creator_fk,
            niche_id=niche_id,
            format_id=format_id,
            views=views,
            likes=int(views * 0.08),
            comments=int(views * 0.005),
            shares=int(views * 0.004),
            posted_at=posted_at,
            raw_url=f"https://www.tiktok.com/@c{creator_fk}/video/{video_id}",
            arbitrage_ratio=12.0,
            niche_relative_ratio=5.0,
            is_ad_suspect=is_ad_suspect,
            status=status,
        )
    )
    return pk


def test_snapshot_updater_all_four_market_stage_transitions(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    day1 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    fmt = repo.create_format(
        slug="price-tier-comparison-challenge",
        name="price-tier comparison challenge",
        archetype="price-tier comparison challenge",
        hook_pattern="Visual: split screen",
        barrier_to_entry=BarrierToEntry.LOW,
        market_stage=MarketStage.UNVERIFIED,
        seen_at=day1,
    )

    # Day 1: single creator -> UNVERIFIED
    _seed_analyzed_video(
        repo,
        video_id="d1-v1",
        creator_fk=1,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=120_000,
        posted_at=day1 - timedelta(hours=3),
    )
    snaps_d1 = recompute_format_snapshots([(fmt.id, target_niche.id)], repo, reference_time=day1)
    assert len(snaps_d1) == 1
    assert snaps_d1[0].unique_creators_7d == 1
    assert snaps_d1[0].median_views_7d == 120_000
    assert snaps_d1[0].market_stage == MarketStage.UNVERIFIED
    assert repo.formats[fmt.id].market_stage == MarketStage.UNVERIFIED

    # Day 2: 2nd creator joins (1 -> 2), median_views >= min_views -> EARLY_ARBITRAGE
    day2 = day1 + timedelta(days=1)
    _seed_analyzed_video(
        repo,
        video_id="d2-v2",
        creator_fk=2,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=140_000,
        posted_at=day2 - timedelta(hours=2),
    )
    snaps_d2 = recompute_format_snapshots([(fmt.id, target_niche.id)], repo, reference_time=day2)
    assert snaps_d2[0].unique_creators_7d == 2
    assert snaps_d2[0].outlier_videos_7d == 2
    assert snaps_d2[0].median_views_7d == 130_000
    assert snaps_d2[0].market_stage == MarketStage.EARLY_ARBITRAGE
    assert repo.formats[fmt.id].market_stage == MarketStage.EARLY_ARBITRAGE

    # Day 3: sharp creator supply jump (2 -> 4, +100% >= +50%) with strong views -> PEAKING
    day3 = day2 + timedelta(days=1)
    for creator_fk in (3, 4):
        _seed_analyzed_video(
            repo,
            video_id=f"d3-v{creator_fk}",
            creator_fk=creator_fk,
            niche_id=target_niche.id,
            format_id=fmt.id,
            views=150_000,
            posted_at=day3 - timedelta(hours=2),
        )
    snaps_d3 = recompute_format_snapshots([(fmt.id, target_niche.id)], repo, reference_time=day3)
    assert snaps_d3[0].unique_creators_7d == 4
    assert snaps_d3[0].market_stage == MarketStage.PEAKING
    assert repo.formats[fmt.id].market_stage == MarketStage.PEAKING

    # Day 11: prior videos age out of 7d window; 5 creators post lower-view videos (-50% <= -25%) -> SATURATED
    day11 = day3 + timedelta(days=8)
    for creator_fk in (5, 6, 7, 8, 9):
        _seed_analyzed_video(
            repo,
            video_id=f"d11-v{creator_fk}",
            creator_fk=creator_fk,
            niche_id=target_niche.id,
            format_id=fmt.id,
            views=65_000,
            posted_at=day11 - timedelta(hours=4),
        )
    snaps_d11 = recompute_format_snapshots([(fmt.id, target_niche.id)], repo, reference_time=day11)
    assert snaps_d11[0].unique_creators_7d == 5
    assert snaps_d11[0].median_views_7d == 65_000
    assert snaps_d11[0].market_stage == MarketStage.SATURATED
    assert repo.formats[fmt.id].market_stage == MarketStage.SATURATED


def test_snapshot_excludes_stale_noise_and_ad_suspect_videos_and_is_same_day_idempotent(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    fmt = repo.create_format(
        slug="pov-process-breakdown",
        name="POV process breakdown",
        archetype="POV process breakdown",
        hook_pattern="Visual: overhead hands",
        barrier_to_entry=BarrierToEntry.MEDIUM,
        market_stage=MarketStage.UNVERIFIED,
        seen_at=reference_time - timedelta(days=10),
    )

    # Prior day snapshot with 2 creators, 100k median
    repo.upsert_format_snapshot(
        FormatSnapshotRecord(
            format_id=fmt.id,
            niche_id=target_niche.id,
            snapshot_date=(reference_time - timedelta(days=1)).date(),
            unique_creators_7d=2,
            outlier_videos_7d=2,
            median_views_7d=100_000,
            market_stage=MarketStage.EARLY_ARBITRAGE,
        )
    )

    # Qualifying 7d videos (2 distinct creators)
    _seed_analyzed_video(
        repo,
        video_id="ok-1",
        creator_fk=1,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=110_000,
        posted_at=reference_time - timedelta(days=1),
    )
    _seed_analyzed_video(
        repo,
        video_id="ok-2",
        creator_fk=2,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=130_000,
        posted_at=reference_time - timedelta(hours=6),
    )
    # Must be excluded: > 7 days old, noise status, and ad suspect
    _seed_analyzed_video(
        repo,
        video_id="stale-3",
        creator_fk=3,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=500_000,
        posted_at=reference_time - timedelta(days=9),
    )
    _seed_analyzed_video(
        repo,
        video_id="noise-4",
        creator_fk=4,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=900_000,
        posted_at=reference_time - timedelta(hours=2),
        status=VideoStatus.NOISE,
    )
    _seed_analyzed_video(
        repo,
        video_id="ad-5",
        creator_fk=5,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=800_000,
        posted_at=reference_time - timedelta(hours=1),
        is_ad_suspect=True,
    )

    first = recompute_format_snapshots(
        [(fmt.id, target_niche.id)],
        repo,
        reference_time=reference_time,
    )
    assert first[0].unique_creators_7d == 2
    assert first[0].outlier_videos_7d == 2
    assert first[0].median_views_7d == 120_000
    assert first[0].market_stage == MarketStage.EARLY_ARBITRAGE

    # Same-day recompute after a 3rd creator lands compares against YESTERDAY (2 -> 3 = +50% -> PEAKING)
    _seed_analyzed_video(
        repo,
        video_id="ok-3",
        creator_fk=6,
        niche_id=target_niche.id,
        format_id=fmt.id,
        views=150_000,
        posted_at=reference_time - timedelta(minutes=10),
    )
    second = recompute_format_snapshots(
        [(fmt.id, target_niche.id)],
        repo,
        reference_time=reference_time,
    )
    assert second[0].unique_creators_7d == 3
    assert second[0].market_stage == MarketStage.PEAKING
    assert repo.formats[fmt.id].market_stage == MarketStage.PEAKING
    # Still only 2 snapshot rows total (yesterday + today upserted in place)
    assert len(repo.format_snapshots) == 2


def test_multi_niche_format_prefers_target_pool_stage(
    target_niche: NicheConfig,
    donor_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    repo.add_niche(donor_niche)
    fmt = repo.create_format(
        slug="3-question-street-trivia",
        name="3-question street trivia",
        archetype="3-question street trivia",
        hook_pattern="Visual: mic thrust",
        barrier_to_entry=BarrierToEntry.LOW,
        market_stage=MarketStage.UNVERIFIED,
        seen_at=reference_time - timedelta(days=5),
    )

    # Donor niche has saturated snapshot
    repo.upsert_format_snapshot(
        FormatSnapshotRecord(
            format_id=fmt.id,
            niche_id=donor_niche.id,
            snapshot_date=(reference_time - timedelta(days=1)).date(),
            unique_creators_7d=6,
            outlier_videos_7d=10,
            median_views_7d=400_000,
            market_stage=MarketStage.PEAKING,
        )
    )
    for idx in range(1, 7):
        _seed_analyzed_video(
            repo,
            video_id=f"donor-{idx}",
            creator_fk=100 + idx,
            niche_id=donor_niche.id,
            format_id=fmt.id,
            views=200_000,
            posted_at=reference_time - timedelta(hours=idx),
        )

    # Target niche has fresh early arbitrage (2 creators >= min_views)
    for idx in (1, 2):
        _seed_analyzed_video(
            repo,
            video_id=f"target-{idx}",
            creator_fk=idx,
            niche_id=target_niche.id,
            format_id=fmt.id,
            views=110_000,
            posted_at=reference_time - timedelta(hours=idx),
        )

    snaps = recompute_format_snapshots(
        [(fmt.id, donor_niche.id), (fmt.id, target_niche.id)],
        repo,
        reference_time=reference_time,
    )
    by_niche = {s.niche_id: s.market_stage for s in snaps}
    assert by_niche[donor_niche.id] == MarketStage.SATURATED
    assert by_niche[target_niche.id] == MarketStage.EARLY_ARBITRAGE
    # Target pool takes precedence for `formats.market_stage`
    assert repo.formats[fmt.id].market_stage == MarketStage.EARLY_ARBITRAGE
