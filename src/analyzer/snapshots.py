"""Post-batch snapshot updater recomputing `format_snapshots` and `formats.market_stage`."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from statistics import median

from src.db.repository import Repository
from src.models.domain import (
    FormatSnapshotMetrics,
    FormatSnapshotRecord,
    MarketStage,
    PoolType,
)
from src.scoring.market_stage import classify_market_stage

_STAGE_PRIORITY: dict[MarketStage, int] = {
    MarketStage.UNVERIFIED: 0,
    MarketStage.EARLY_ARBITRAGE: 1,
    MarketStage.PEAKING: 2,
    MarketStage.SATURATED: 3,
}


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _derive_format_market_stage(
    snapshots: list[FormatSnapshotRecord],
    repo: Repository,
) -> MarketStage:
    """Derive a single `formats.market_stage` across a format's latest per-niche snapshots.

    Prefer active target-pool niches when present; otherwise fall back to donor snapshots.
    Within the chosen pool, select the most mature stage so saturation is never masked.
    """
    if not snapshots:
        return MarketStage.UNVERIFIED

    target_snaps: list[FormatSnapshotRecord] = []
    for snap in snapshots:
        niche = repo.get_niche(snap.niche_id)
        if niche.pool_type == PoolType.TARGET:
            target_snaps.append(snap)

    pool = target_snaps if target_snaps else snapshots
    return max(
        (snap.market_stage for snap in pool),
        key=lambda stage: _STAGE_PRIORITY[stage],
    )


def recompute_format_snapshots(
    affected_pairs: Iterable[tuple[int, int]],
    repo: Repository,
    *,
    reference_time: datetime,
    window_days: int = 7,
) -> list[FormatSnapshotRecord]:
    """Recompute 7-day rolling `format_snapshots` and update `formats.market_stage`.

    For each unique `(format_id, niche_id)` pair:
    1. Aggregates qualifying non-ad `analyzed`/`approved` videos in `[reference_time - 7d, reference_time]`.
    2. Loads the most recent prior-day snapshot (`snapshot_date < reference_time.date()`).
    3. Calls deterministic `classify_market_stage()` from `src.scoring.market_stage`.
    4. Upserts the `format_snapshots` row for `(format_id, niche_id, snapshot_date)`.
    5. Updates `formats.market_stage` for every affected `format_id`.
    """
    ref_utc = _ensure_utc(reference_time)
    snapshot_date = ref_utc.date()
    window_start = ref_utc - timedelta(days=window_days)

    unique_pairs = sorted(set(affected_pairs))
    updated_snapshots: list[FormatSnapshotRecord] = []
    affected_format_ids: set[int] = set()

    for format_id, niche_id in unique_pairs:
        niche_config = repo.get_niche(niche_id)
        window_videos = repo.list_format_videos_in_window(
            format_id,
            niche_id,
            since=window_start,
            until=ref_utc,
        )

        unique_creators_7d = len({v.creator_fk for v in window_videos})
        outlier_videos_7d = len(window_videos)
        median_views_7d = (
            int(median([v.views for v in window_videos]))
            if window_videos
            else 0
        )

        current_metrics = FormatSnapshotMetrics(
            unique_creators_7d=unique_creators_7d,
            outlier_videos_7d=outlier_videos_7d,
            median_views_7d=median_views_7d,
        )

        previous_record = repo.get_previous_format_snapshot(
            format_id,
            niche_id,
            before_date=snapshot_date,
        )
        previous_metrics = (
            FormatSnapshotMetrics(
                unique_creators_7d=previous_record.unique_creators_7d,
                outlier_videos_7d=previous_record.outlier_videos_7d,
                median_views_7d=previous_record.median_views_7d,
            )
            if previous_record is not None
            else None
        )

        stage = classify_market_stage(current_metrics, previous_metrics, niche_config)

        snapshot_record = FormatSnapshotRecord(
            format_id=format_id,
            niche_id=niche_id,
            snapshot_date=snapshot_date,
            unique_creators_7d=unique_creators_7d,
            outlier_videos_7d=outlier_videos_7d,
            median_views_7d=median_views_7d,
            market_stage=stage,
        )
        repo.upsert_format_snapshot(snapshot_record)
        updated_snapshots.append(snapshot_record)
        affected_format_ids.add(format_id)

    for format_id in sorted(affected_format_ids):
        latest_snapshots = repo.list_latest_format_snapshots(format_id)
        derived_stage = _derive_format_market_stage(latest_snapshots, repo)
        repo.update_format_market_stage(
            format_id,
            derived_stage,
            last_seen_at=ref_utc,
        )

    return updated_snapshots
