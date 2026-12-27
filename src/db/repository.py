"""Typed persistence layer with resilient Postgres and in-memory implementations."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
from typing import Any, Protocol, TypeVar

from src.db.connection import run_with_pg_retry
from src.models.domain import (
    BarrierToEntry,
    BaselineResult,
    CachedCreator,
    CreatorProfileSnapshot,
    FeedbackAction,
    FeedbackEvent,
    FormatRecord,
    FormatSnapshotRecord,
    MarketStage,
    NicheConfig,
    NicheSeed,
    PersistedVideo,
    Platform,
    PoolType,
    RecommendedPlay,
    ScanRunRecord,
    ScanRunStatus,
    ScoredVideoRecord,
    TargetType,
    TriggerType,
    VideoAnalysisUpdate,
    VideoStatus,
    WatchTarget,
    WatchTargetSeed,
)

_T = TypeVar("_T")


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class Repository(Protocol):
    """Persistence contract enforced by both PostgresRepository and InMemoryRepository."""

    def get_creator(
        self,
        platform: Platform,
        creator_id: str,
    ) -> CachedCreator | None:
        """Fetch cached creator metadata keyed by `(platform, creator_id)`, if present."""

    def upsert_creator(
        self,
        profile: CreatorProfileSnapshot,
        baseline: BaselineResult,
    ) -> int:
        """Insert or update a creator keyed by `(platform, creator_id)` and return its PK."""

    def upsert_video(self, record: ScoredVideoRecord) -> tuple[int, bool]:
        """Insert or update a video keyed by `(platform, video_id)`.

        Returns `(video_pk, created)` where `created` is True on insert and False on update.
        """

    def upsert_format_snapshot(self, snapshot: FormatSnapshotRecord) -> int:
        """Insert or update a format snapshot keyed by `(format_id, niche_id, snapshot_date)`."""

    def create_scan_run(
        self,
        trigger_type: TriggerType,
        niche_id: int | None,
        started_at: datetime,
    ) -> int:
        """Create a `scan_runs` row in `running` status and return its PK."""

    def finish_scan_run(
        self,
        scan_run_id: int,
        *,
        status: ScanRunStatus,
        items_scraped_pass1: int,
        items_enriched_pass2: int,
        outliers_flagged: int,
        finished_at: datetime,
    ) -> None:
        """Finalize a `scan_runs` row with pass counts and end timestamp."""

    # --- Phase 2 & 3: Niche Seeding, Analyzer & Snapshot Methods ---

    def upsert_niche(self, seed: NicheSeed) -> NicheConfig:
        """Idempotently insert or update a niche keyed by `slug`."""

    def upsert_watch_target(
        self,
        niche_id: int,
        seed: WatchTargetSeed,
    ) -> WatchTarget:
        """Idempotently insert or update a watch target keyed by `(niche_id, platform, target_type, query_value)`."""

    def deactivate_niches_not_in(self, keep_slugs: Sequence[str]) -> int:
        """Set `active = FALSE` on active niches whose slug is not in `keep_slugs` (never deletes rows)."""

    def deactivate_watch_targets_not_in(self, keep_target_ids: Sequence[int]) -> int:
        """Set `active = FALSE` on active watch targets whose id is not in `keep_target_ids` (never deletes rows)."""

    def get_niche(self, niche_id: int) -> NicheConfig:
        """Load a single niche configuration by primary key."""

    def get_niche_by_slug(self, slug: str) -> NicheConfig:
        """Load a single niche configuration by unique slug."""

    def list_watch_targets(
        self,
        niche_id: int,
        *,
        active_only: bool = True,
    ) -> list[WatchTarget]:
        """Return configured watch targets for a niche."""

    def list_active_target_niches(self) -> list[NicheConfig]:
        """Return all active niches with `pool_type = 'target'`."""

    def list_eligible_outliers(
        self,
        *,
        niche_id: int | None = None,
        limit: int = 50,
    ) -> list[PersistedVideo]:
        """Return videos strictly matching `status = 'outlier' AND is_ad_suspect = FALSE`."""

    def list_formats(self) -> list[FormatRecord]:
        """Return all persisted rows from `formats`."""

    def create_format(
        self,
        *,
        slug: str,
        name: str,
        archetype: str,
        hook_pattern: str | None,
        barrier_to_entry: BarrierToEntry,
        market_stage: MarketStage,
        seen_at: datetime,
    ) -> FormatRecord:
        """Insert a new format row and return it."""

    def touch_format(
        self,
        format_id: int,
        *,
        seen_at: datetime,
        barrier_to_entry: BarrierToEntry | None = None,
    ) -> FormatRecord:
        """Advance `last_seen_at` (and refine `barrier_to_entry` if currently unknown)."""

    def update_format_market_stage(
        self,
        format_id: int,
        market_stage: MarketStage,
        *,
        last_seen_at: datetime | None = None,
    ) -> FormatRecord:
        """Update `formats.market_stage` (and optionally `last_seen_at`)."""

    def save_video_analysis(
        self,
        video_pk: int,
        update: VideoAnalysisUpdate,
    ) -> None:
        """Persist Phase 2 analysis results (or luck downgrade) onto a `videos` row."""

    def list_format_videos_in_window(
        self,
        format_id: int,
        niche_id: int,
        *,
        since: datetime,
        until: datetime,
    ) -> list[PersistedVideo]:
        """Return non-ad `analyzed`/`approved` videos for `(format_id, niche_id)` in `[since, until]`."""

    def get_previous_format_snapshot(
        self,
        format_id: int,
        niche_id: int,
        *,
        before_date: date,
    ) -> FormatSnapshotRecord | None:
        """Return the most recent `format_snapshots` row strictly earlier than `before_date`."""

    def list_latest_format_snapshots(
        self,
        format_id: int,
    ) -> list[FormatSnapshotRecord]:
        """Return the latest snapshot per niche for a given `format_id`."""

    # --- Phase 4: Alert Delivery, Feedback Loop & Bot Status Methods ---

    def list_active_niches(self) -> list[NicheConfig]:
        """Return all active niches across both target and donor pools."""

    def get_creator_by_id(self, creator_pk: int) -> CachedCreator:
        """Load a creator row by primary key."""

    def get_video_by_id(self, video_pk: int) -> PersistedVideo | None:
        """Load a single video row by primary key, or None if missing."""

    def get_video_by_telegram_message_id(
        self,
        telegram_message_id: int,
    ) -> PersistedVideo | None:
        """Load a video row linked to a sent Telegram digest message ID."""

    def get_format_by_id(self, format_id: int) -> FormatRecord | None:
        """Load a format row by primary key, or None if missing."""

    def get_watch_target(self, target_id: int) -> WatchTarget | None:
        """Load a watch target by primary key, or None if missing."""

    def list_unalerted_analyzed_videos(
        self,
        *,
        limit: int = 10,
    ) -> list[PersistedVideo]:
        """Return un-alerted analyzed outliers (`status='analyzed'`, non-ad, non-luck, `alerted_at IS NULL`)."""

    def mark_video_alerted(
        self,
        video_pk: int,
        *,
        alerted_at: datetime,
        telegram_message_id: int,
    ) -> None:
        """Record successful Telegram alert delivery on a `videos` row."""

    def update_video_status(
        self,
        video_pk: int,
        status: VideoStatus,
    ) -> PersistedVideo:
        """Update `videos.status` (e.g. `approved` or `noise`) and return the updated row."""

    def record_feedback_event(
        self,
        *,
        video_id: int | None,
        watch_target_id: int | None,
        telegram_user_id: int,
        action: FeedbackAction,
        created_at: datetime,
    ) -> FeedbackEvent:
        """Insert a `feedback_events` row and update target quality counters when applicable."""

    def deactivate_watch_target(self, target_id: int) -> WatchTarget:
        """Set `watch_targets.active = FALSE` for a muted target."""

    def list_recent_scan_runs(self, *, limit: int = 5) -> list[ScanRunRecord]:
        """Return the most recent `scan_runs` rows ordered by `started_at DESC`."""

    def count_pending_outliers(self) -> int:
        """Count videos currently waiting for Phase 2 analysis (`status='outlier' AND is_ad_suspect=FALSE`)."""

    def count_active_watch_targets(self) -> int:
        """Count active rows in `watch_targets`."""


def _row_to_niche(row: tuple[Any, ...]) -> NicheConfig:
    return NicheConfig(
        id=int(row[0]),
        slug=str(row[1]),
        name=str(row[2]),
        pool_type=PoolType(row[3]),
        min_views=int(row[4]),
        follower_min=int(row[5]),
        follower_max=int(row[6]),
        niche_median_views=int(row[7]),
        recency_days=int(row[8]),
        min_arbitrage_ratio=float(row[9]),
        min_engagement_rate=float(row[10]),
        active=bool(row[11]),
    )


_VIDEO_SELECT_COLUMNS = """
    id, platform, video_id, creator_fk, niche_id, format_id,
    views, likes, comments, shares, posted_at, raw_url,
    arbitrage_ratio, niche_relative_ratio, is_ad_suspect,
    execution_gap_score, transferability_score, recommended_play,
    status, analysis_payload, is_one_off_luck, analyzed_at,
    media_url, subtitle_url, watch_target_id, alerted_at, telegram_message_id
"""


def _row_to_watch_target(row: tuple[Any, ...]) -> WatchTarget:
    return WatchTarget(
        id=int(row[0]),
        niche_id=int(row[1]),
        platform=Platform(row[2]),
        target_type=TargetType(row[3]),
        query_value=str(row[4]),
        active=bool(row[5]),
        noise_count=int(row[6]) if len(row) > 6 and row[6] is not None else 0,
        approved_count=int(row[7]) if len(row) > 7 and row[7] is not None else 0,
    )


def _row_to_cached_creator(row: tuple[Any, ...]) -> CachedCreator:
    return CachedCreator(
        id=int(row[0]),
        platform=Platform(row[1]),
        creator_id=str(row[2]),
        handle=str(row[3]),
        follower_count=int(row[4]),
        median_recent_views=int(row[5]) if row[5] is not None else None,
        low_sample_baseline=bool(row[6]),
        last_checked_at=row[7],
    )


def _row_to_format(row: tuple[Any, ...]) -> FormatRecord:
    return FormatRecord(
        id=int(row[0]),
        slug=str(row[1]),
        name=str(row[2]),
        archetype=str(row[3]),
        hook_pattern=str(row[4]) if row[4] is not None else None,
        barrier_to_entry=BarrierToEntry(row[5]),
        market_stage=MarketStage(row[6]),
        first_seen_at=row[7],
        last_seen_at=row[8],
    )


def _row_to_persisted_video(row: tuple[Any, ...]) -> PersistedVideo:
    payload = row[19]
    if isinstance(payload, str):
        payload = json.loads(payload)
    media_url = str(row[22]) if len(row) > 22 and row[22] is not None else None
    subtitle_url = str(row[23]) if len(row) > 23 and row[23] is not None else None
    watch_target_id = int(row[24]) if len(row) > 24 and row[24] is not None else None
    alerted_at = row[25] if len(row) > 25 else None
    telegram_message_id = int(row[26]) if len(row) > 26 and row[26] is not None else None
    return PersistedVideo(
        id=int(row[0]),
        platform=Platform(row[1]),
        video_id=str(row[2]),
        creator_fk=int(row[3]),
        niche_id=int(row[4]),
        watch_target_id=watch_target_id,
        format_id=int(row[5]) if row[5] is not None else None,
        views=int(row[6]),
        likes=int(row[7]),
        comments=int(row[8]),
        shares=int(row[9]),
        posted_at=row[10],
        raw_url=str(row[11]),
        media_url=media_url,
        subtitle_url=subtitle_url,
        arbitrage_ratio=float(row[12]) if row[12] is not None else None,
        niche_relative_ratio=float(row[13]) if row[13] is not None else None,
        is_ad_suspect=bool(row[14]),
        execution_gap_score=int(row[15]) if row[15] is not None else None,
        transferability_score=int(row[16]) if row[16] is not None else None,
        recommended_play=RecommendedPlay(row[17]) if row[17] is not None else None,
        status=VideoStatus(row[18]),
        is_one_off_luck=bool(row[20]),
        analysis_payload=payload,
        analyzed_at=row[21],
        alerted_at=alerted_at,
        telegram_message_id=telegram_message_id,
    )


def _row_to_feedback_event(row: tuple[Any, ...]) -> FeedbackEvent:
    return FeedbackEvent(
        id=int(row[0]),
        video_id=int(row[1]) if row[1] is not None else None,
        watch_target_id=int(row[2]) if row[2] is not None else None,
        telegram_user_id=int(row[3]),
        action=FeedbackAction(row[4]),
        created_at=row[5],
    )


def _row_to_scan_run(row: tuple[Any, ...]) -> ScanRunRecord:
    return ScanRunRecord(
        id=int(row[0]),
        trigger_type=TriggerType(row[1]),
        niche_id=int(row[2]) if row[2] is not None else None,
        status=ScanRunStatus(row[3]),
        items_scraped_pass1=int(row[4]),
        items_enriched_pass2=int(row[5]),
        outliers_flagged=int(row[6]),
        started_at=row[7],
        finished_at=row[8],
    )


def _row_to_snapshot(row: tuple[Any, ...]) -> FormatSnapshotRecord:
    return FormatSnapshotRecord(
        format_id=int(row[0]),
        niche_id=int(row[1]),
        snapshot_date=row[2],
        unique_creators_7d=int(row[3]),
        outlier_videos_7d=int(row[4]),
        median_views_7d=int(row[5]),
        market_stage=MarketStage(row[6]),
    )


class PostgresRepository:
    """Resilient PostgreSQL repository backed by a psycopg v3 connection."""

    def __init__(
        self,
        conn: Any,
        *,
        connection_factory: Callable[[], Any] | None = None,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._conn = conn
        self._connection_factory = connection_factory
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._sleep_fn = sleep_fn

    def _reconnect(self, _attempt: int, _exc: BaseException) -> None:
        if self._connection_factory is None:
            return
        try:
            self._conn.close()
        except Exception:
            pass
        self._conn = self._connection_factory()

    def _execute(self, operation: Callable[[], _T]) -> _T:
        return run_with_pg_retry(
            operation,
            max_retries=self._max_retries,
            backoff_base_seconds=self._backoff_base_seconds,
            sleep_fn=self._sleep_fn,
            on_retry=self._reconnect if self._connection_factory is not None else None,
        )

    def get_creator(
        self,
        platform: Platform,
        creator_id: str,
    ) -> CachedCreator | None:
        sql = """
            SELECT id, platform, creator_id, handle, follower_count,
                   median_recent_views, low_sample_baseline, last_checked_at
            FROM creators
            WHERE platform = %s AND creator_id = %s;
        """

        def _op() -> CachedCreator | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (platform.value, creator_id))
                row = cur.fetchone()
                return _row_to_cached_creator(row) if row is not None else None

        return self._execute(_op)

    def upsert_creator(
        self,
        profile: CreatorProfileSnapshot,
        baseline: BaselineResult,
    ) -> int:
        sql = """
            INSERT INTO creators (
                platform,
                creator_id,
                handle,
                follower_count,
                median_recent_views,
                low_sample_baseline,
                last_checked_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (platform, creator_id) DO UPDATE SET
                handle = EXCLUDED.handle,
                follower_count = EXCLUDED.follower_count,
                median_recent_views = EXCLUDED.median_recent_views,
                low_sample_baseline = EXCLUDED.low_sample_baseline,
                last_checked_at = EXCLUDED.last_checked_at,
                updated_at = now()
            RETURNING id;
        """

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        profile.platform.value,
                        profile.creator_id,
                        profile.handle,
                        profile.follower_count,
                        baseline.median_recent_views,
                        baseline.low_sample_baseline,
                        profile.fetched_at,
                    ),
                )
                row = cur.fetchone()
                return int(row[0])

        return self._execute(_op)

    def upsert_video(self, record: ScoredVideoRecord) -> tuple[int, bool]:
        sql = """
            INSERT INTO videos (
                platform,
                video_id,
                creator_fk,
                niche_id,
                watch_target_id,
                format_id,
                views,
                likes,
                comments,
                shares,
                posted_at,
                raw_url,
                media_url,
                subtitle_url,
                arbitrage_ratio,
                niche_relative_ratio,
                is_ad_suspect,
                execution_gap_score,
                transferability_score,
                recommended_play,
                status
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            ON CONFLICT (platform, video_id) DO UPDATE SET
                creator_fk = EXCLUDED.creator_fk,
                niche_id = EXCLUDED.niche_id,
                watch_target_id = COALESCE(EXCLUDED.watch_target_id, videos.watch_target_id),
                format_id = COALESCE(EXCLUDED.format_id, videos.format_id),
                views = EXCLUDED.views,
                likes = EXCLUDED.likes,
                comments = EXCLUDED.comments,
                shares = EXCLUDED.shares,
                posted_at = EXCLUDED.posted_at,
                raw_url = EXCLUDED.raw_url,
                media_url = COALESCE(EXCLUDED.media_url, videos.media_url),
                subtitle_url = COALESCE(EXCLUDED.subtitle_url, videos.subtitle_url),
                arbitrage_ratio = EXCLUDED.arbitrage_ratio,
                niche_relative_ratio = EXCLUDED.niche_relative_ratio,
                is_ad_suspect = EXCLUDED.is_ad_suspect,
                execution_gap_score = COALESCE(EXCLUDED.execution_gap_score, videos.execution_gap_score),
                transferability_score = COALESCE(EXCLUDED.transferability_score, videos.transferability_score),
                recommended_play = COALESCE(EXCLUDED.recommended_play, videos.recommended_play),
                status = CASE
                    WHEN videos.status IN ('analyzed', 'approved') THEN videos.status
                    ELSE EXCLUDED.status
                END,
                updated_at = now()
            RETURNING id, (xmax = 0) AS inserted;
        """

        def _op() -> tuple[int, bool]:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        record.platform.value,
                        record.video_id,
                        record.creator_fk,
                        record.niche_id,
                        record.watch_target_id,
                        record.format_id,
                        record.views,
                        record.likes,
                        record.comments,
                        record.shares,
                        record.posted_at,
                        record.raw_url,
                        record.media_url,
                        record.subtitle_url,
                        round(record.arbitrage_ratio, 4),
                        round(record.niche_relative_ratio, 4),
                        record.is_ad_suspect,
                        record.execution_gap_score,
                        record.transferability_score,
                        record.recommended_play.value if record.recommended_play else None,
                        record.status.value,
                    ),
                )
                row = cur.fetchone()
                return int(row[0]), bool(row[1])

        return self._execute(_op)

    def upsert_format_snapshot(self, snapshot: FormatSnapshotRecord) -> int:
        sql = """
            INSERT INTO format_snapshots (
                format_id,
                niche_id,
                snapshot_date,
                unique_creators_7d,
                outlier_videos_7d,
                median_views_7d,
                market_stage
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (format_id, niche_id, snapshot_date) DO UPDATE SET
                unique_creators_7d = EXCLUDED.unique_creators_7d,
                outlier_videos_7d = EXCLUDED.outlier_videos_7d,
                median_views_7d = EXCLUDED.median_views_7d,
                market_stage = EXCLUDED.market_stage
            RETURNING id;
        """

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        snapshot.format_id,
                        snapshot.niche_id,
                        snapshot.snapshot_date,
                        snapshot.unique_creators_7d,
                        snapshot.outlier_videos_7d,
                        snapshot.median_views_7d,
                        snapshot.market_stage.value,
                    ),
                )
                row = cur.fetchone()
                return int(row[0])

        return self._execute(_op)

    def create_scan_run(
        self,
        trigger_type: TriggerType,
        niche_id: int | None,
        started_at: datetime,
    ) -> int:
        sql = """
            INSERT INTO scan_runs (trigger_type, niche_id, status, started_at)
            VALUES (%s, %s, %s, %s)
            RETURNING id;
        """

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        trigger_type.value,
                        niche_id,
                        ScanRunStatus.RUNNING.value,
                        started_at,
                    ),
                )
                row = cur.fetchone()
                return int(row[0])

        return self._execute(_op)

    def finish_scan_run(
        self,
        scan_run_id: int,
        *,
        status: ScanRunStatus,
        items_scraped_pass1: int,
        items_enriched_pass2: int,
        outliers_flagged: int,
        finished_at: datetime,
    ) -> None:
        sql = """
            UPDATE scan_runs
            SET status = %s,
                items_scraped_pass1 = %s,
                items_enriched_pass2 = %s,
                outliers_flagged = %s,
                finished_at = %s
            WHERE id = %s;
        """

        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        status.value,
                        items_scraped_pass1,
                        items_enriched_pass2,
                        outliers_flagged,
                        finished_at,
                        scan_run_id,
                    ),
                )

        self._execute(_op)

    def upsert_niche(self, seed: NicheSeed) -> NicheConfig:
        sql = """
            INSERT INTO niches (
                slug,
                name,
                pool_type,
                min_views,
                follower_min,
                follower_max,
                niche_median_views,
                recency_days,
                min_arbitrage_ratio,
                min_engagement_rate,
                active
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (slug) DO UPDATE SET
                name = EXCLUDED.name,
                pool_type = EXCLUDED.pool_type,
                min_views = EXCLUDED.min_views,
                follower_min = EXCLUDED.follower_min,
                follower_max = EXCLUDED.follower_max,
                niche_median_views = EXCLUDED.niche_median_views,
                recency_days = EXCLUDED.recency_days,
                min_arbitrage_ratio = EXCLUDED.min_arbitrage_ratio,
                min_engagement_rate = EXCLUDED.min_engagement_rate,
                active = EXCLUDED.active,
                updated_at = now()
            RETURNING id, slug, name, pool_type, min_views, follower_min, follower_max,
                      niche_median_views, recency_days, min_arbitrage_ratio,
                      min_engagement_rate, active;
        """

        def _op() -> NicheConfig:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        seed.slug,
                        seed.name,
                        seed.pool_type.value,
                        seed.min_views,
                        seed.follower_min,
                        seed.follower_max,
                        seed.niche_median_views,
                        seed.recency_days,
                        seed.min_arbitrage_ratio,
                        seed.min_engagement_rate,
                        seed.active,
                    ),
                )
                return _row_to_niche(cur.fetchone())

        return self._execute(_op)

    def upsert_watch_target(
        self,
        niche_id: int,
        seed: WatchTargetSeed,
    ) -> WatchTarget:
        sql = """
            INSERT INTO watch_targets (
                niche_id,
                platform,
                target_type,
                query_value,
                active
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (niche_id, platform, target_type, query_value) DO UPDATE SET
                active = EXCLUDED.active
            RETURNING id, niche_id, platform, target_type, query_value, active,
                      noise_count, approved_count;
        """

        def _op() -> WatchTarget:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        niche_id,
                        seed.platform.value,
                        seed.target_type.value,
                        seed.query_value,
                        seed.active,
                    ),
                )
                return _row_to_watch_target(cur.fetchone())

        return self._execute(_op)

    def deactivate_niches_not_in(self, keep_slugs: Sequence[str]) -> int:
        slugs = list(keep_slugs)
        if slugs:
            sql = """
                UPDATE niches
                SET active = false,
                    updated_at = now()
                WHERE active = true
                  AND NOT (slug = ANY(%s))
                RETURNING id;
            """
            params: tuple[Any, ...] | None = (slugs,)
        else:
            sql = """
                UPDATE niches
                SET active = false,
                    updated_at = now()
                WHERE active = true
                RETURNING id;
            """
            params = None

        def _op() -> int:
            with self._conn.cursor() as cur:
                if params is not None:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return len(cur.fetchall())

        return self._execute(_op)

    def deactivate_watch_targets_not_in(self, keep_target_ids: Sequence[int]) -> int:
        target_ids = list(keep_target_ids)
        if target_ids:
            sql = """
                UPDATE watch_targets
                SET active = false
                WHERE active = true
                  AND NOT (id = ANY(%s))
                RETURNING id;
            """
            params: tuple[Any, ...] | None = (target_ids,)
        else:
            sql = """
                UPDATE watch_targets
                SET active = false
                WHERE active = true
                RETURNING id;
            """
            params = None

        def _op() -> int:
            with self._conn.cursor() as cur:
                if params is not None:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return len(cur.fetchall())

        return self._execute(_op)

    def get_niche(self, niche_id: int) -> NicheConfig:
        sql = """
            SELECT id, slug, name, pool_type, min_views, follower_min, follower_max,
                   niche_median_views, recency_days, min_arbitrage_ratio,
                   min_engagement_rate, active
            FROM niches
            WHERE id = %s;
        """

        def _op() -> NicheConfig:
            with self._conn.cursor() as cur:
                cur.execute(sql, (niche_id,))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Niche id={niche_id} not found")
                return _row_to_niche(row)

        return self._execute(_op)

    def get_niche_by_slug(self, slug: str) -> NicheConfig:
        sql = """
            SELECT id, slug, name, pool_type, min_views, follower_min, follower_max,
                   niche_median_views, recency_days, min_arbitrage_ratio,
                   min_engagement_rate, active
            FROM niches
            WHERE slug = %s;
        """

        def _op() -> NicheConfig:
            with self._conn.cursor() as cur:
                cur.execute(sql, (slug,))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Niche slug={slug!r} not found")
                return _row_to_niche(row)

        return self._execute(_op)

    def list_watch_targets(
        self,
        niche_id: int,
        *,
        active_only: bool = True,
    ) -> list[WatchTarget]:
        sql = """
            SELECT id, niche_id, platform, target_type, query_value, active,
                   noise_count, approved_count
            FROM watch_targets
            WHERE niche_id = %s
        """
        if active_only:
            sql += " AND active = true"
        sql += " ORDER BY id ASC;"

        def _op() -> list[WatchTarget]:
            with self._conn.cursor() as cur:
                cur.execute(sql, (niche_id,))
                return [_row_to_watch_target(row) for row in cur.fetchall()]

        return self._execute(_op)

    def list_active_target_niches(self) -> list[NicheConfig]:
        sql = """
            SELECT id, slug, name, pool_type, min_views, follower_min, follower_max,
                   niche_median_views, recency_days, min_arbitrage_ratio,
                   min_engagement_rate, active
            FROM niches
            WHERE pool_type = 'target' AND active = true
            ORDER BY id ASC;
        """

        def _op() -> list[NicheConfig]:
            with self._conn.cursor() as cur:
                cur.execute(sql)
                return [_row_to_niche(row) for row in cur.fetchall()]

        return self._execute(_op)

    def list_eligible_outliers(
        self,
        *,
        niche_id: int | None = None,
        limit: int = 50,
    ) -> list[PersistedVideo]:
        base_select = f"""
            SELECT {_VIDEO_SELECT_COLUMNS}
            FROM videos
            WHERE status = 'outlier'
              AND is_ad_suspect = false
        """
        params: list[Any] = []
        if niche_id is not None:
            base_select += " AND niche_id = %s"
            params.append(niche_id)
        base_select += " ORDER BY posted_at DESC, id ASC LIMIT %s;"
        params.append(limit)

        def _op() -> list[PersistedVideo]:
            with self._conn.cursor() as cur:
                cur.execute(base_select, tuple(params))
                return [_row_to_persisted_video(row) for row in cur.fetchall()]

        return self._execute(_op)

    def list_formats(self) -> list[FormatRecord]:
        sql = """
            SELECT id, slug, name, archetype, hook_pattern,
                   barrier_to_entry, market_stage, first_seen_at, last_seen_at
            FROM formats
            ORDER BY id ASC;
        """

        def _op() -> list[FormatRecord]:
            with self._conn.cursor() as cur:
                cur.execute(sql)
                return [_row_to_format(row) for row in cur.fetchall()]

        return self._execute(_op)

    def create_format(
        self,
        *,
        slug: str,
        name: str,
        archetype: str,
        hook_pattern: str | None,
        barrier_to_entry: BarrierToEntry,
        market_stage: MarketStage,
        seen_at: datetime,
    ) -> FormatRecord:
        seen_utc = _ensure_utc(seen_at)
        sql = """
            INSERT INTO formats (
                slug,
                name,
                archetype,
                hook_pattern,
                barrier_to_entry,
                market_stage,
                first_seen_at,
                last_seen_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, slug, name, archetype, hook_pattern,
                      barrier_to_entry, market_stage, first_seen_at, last_seen_at;
        """

        def _op() -> FormatRecord:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        slug,
                        name,
                        archetype,
                        hook_pattern,
                        barrier_to_entry.value,
                        market_stage.value,
                        seen_utc,
                        seen_utc,
                    ),
                )
                return _row_to_format(cur.fetchone())

        return self._execute(_op)

    def touch_format(
        self,
        format_id: int,
        *,
        seen_at: datetime,
        barrier_to_entry: BarrierToEntry | None = None,
    ) -> FormatRecord:
        seen_utc = _ensure_utc(seen_at)
        sql = """
            UPDATE formats
            SET last_seen_at = GREATEST(last_seen_at, %s),
                barrier_to_entry = CASE
                    WHEN barrier_to_entry = 'unknown' AND %s IS NOT NULL THEN %s
                    ELSE barrier_to_entry
                END
            WHERE id = %s
            RETURNING id, slug, name, archetype, hook_pattern,
                      barrier_to_entry, market_stage, first_seen_at, last_seen_at;
        """
        barrier_val = barrier_to_entry.value if barrier_to_entry is not None else None

        def _op() -> FormatRecord:
            with self._conn.cursor() as cur:
                cur.execute(sql, (seen_utc, barrier_val, barrier_val, format_id))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Format id={format_id} not found")
                return _row_to_format(row)

        return self._execute(_op)

    def update_format_market_stage(
        self,
        format_id: int,
        market_stage: MarketStage,
        *,
        last_seen_at: datetime | None = None,
    ) -> FormatRecord:
        seen_utc = _ensure_utc(last_seen_at) if last_seen_at is not None else None
        sql = """
            UPDATE formats
            SET market_stage = %s,
                last_seen_at = CASE
                    WHEN %s IS NOT NULL THEN GREATEST(last_seen_at, %s)
                    ELSE last_seen_at
                END
            WHERE id = %s
            RETURNING id, slug, name, archetype, hook_pattern,
                      barrier_to_entry, market_stage, first_seen_at, last_seen_at;
        """

        def _op() -> FormatRecord:
            with self._conn.cursor() as cur:
                cur.execute(sql, (market_stage.value, seen_utc, seen_utc, format_id))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Format id={format_id} not found")
                return _row_to_format(row)

        return self._execute(_op)

    def save_video_analysis(
        self,
        video_pk: int,
        update: VideoAnalysisUpdate,
    ) -> None:
        sql = """
            UPDATE videos
            SET format_id = %s,
                execution_gap_score = %s,
                transferability_score = %s,
                recommended_play = %s,
                status = %s,
                is_one_off_luck = %s,
                analysis_payload = %s::jsonb,
                analyzed_at = %s,
                updated_at = now()
            WHERE id = %s;
        """

        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        update.format_id,
                        update.execution_gap_score,
                        update.transferability_score,
                        update.recommended_play.value if update.recommended_play else None,
                        update.status.value,
                        update.is_one_off_luck,
                        json.dumps(update.analysis_payload),
                        update.analyzed_at,
                        video_pk,
                    ),
                )

        self._execute(_op)

    def list_format_videos_in_window(
        self,
        format_id: int,
        niche_id: int,
        *,
        since: datetime,
        until: datetime,
    ) -> list[PersistedVideo]:
        sql = f"""
            SELECT {_VIDEO_SELECT_COLUMNS}
            FROM videos
            WHERE format_id = %s
              AND niche_id = %s
              AND is_ad_suspect = false
              AND status IN ('analyzed', 'approved')
              AND posted_at >= %s
              AND posted_at <= %s
            ORDER BY posted_at DESC, id ASC;
        """

        def _op() -> list[PersistedVideo]:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (format_id, niche_id, _ensure_utc(since), _ensure_utc(until)),
                )
                return [_row_to_persisted_video(row) for row in cur.fetchall()]

        return self._execute(_op)

    def get_previous_format_snapshot(
        self,
        format_id: int,
        niche_id: int,
        *,
        before_date: date,
    ) -> FormatSnapshotRecord | None:
        sql = """
            SELECT format_id, niche_id, snapshot_date,
                   unique_creators_7d, outlier_videos_7d, median_views_7d, market_stage
            FROM format_snapshots
            WHERE format_id = %s
              AND niche_id = %s
              AND snapshot_date < %s
            ORDER BY snapshot_date DESC
            LIMIT 1;
        """

        def _op() -> FormatSnapshotRecord | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (format_id, niche_id, before_date))
                row = cur.fetchone()
                return _row_to_snapshot(row) if row is not None else None

        return self._execute(_op)

    def list_latest_format_snapshots(
        self,
        format_id: int,
    ) -> list[FormatSnapshotRecord]:
        sql = """
            SELECT DISTINCT ON (niche_id)
                   format_id, niche_id, snapshot_date,
                   unique_creators_7d, outlier_videos_7d, median_views_7d, market_stage
            FROM format_snapshots
            WHERE format_id = %s
            ORDER BY niche_id ASC, snapshot_date DESC;
        """

        def _op() -> list[FormatSnapshotRecord]:
            with self._conn.cursor() as cur:
                cur.execute(sql, (format_id,))
                return [_row_to_snapshot(row) for row in cur.fetchall()]

        return self._execute(_op)

    def list_active_niches(self) -> list[NicheConfig]:
        sql = """
            SELECT id, slug, name, pool_type, min_views, follower_min, follower_max,
                   niche_median_views, recency_days, min_arbitrage_ratio,
                   min_engagement_rate, active
            FROM niches
            WHERE active = true
            ORDER BY id ASC;
        """

        def _op() -> list[NicheConfig]:
            with self._conn.cursor() as cur:
                cur.execute(sql)
                return [_row_to_niche(row) for row in cur.fetchall()]

        return self._execute(_op)

    def get_creator_by_id(self, creator_pk: int) -> CachedCreator:
        sql = """
            SELECT id, platform, creator_id, handle, follower_count,
                   median_recent_views, low_sample_baseline, last_checked_at
            FROM creators
            WHERE id = %s;
        """

        def _op() -> CachedCreator:
            with self._conn.cursor() as cur:
                cur.execute(sql, (creator_pk,))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Creator id={creator_pk} not found")
                return _row_to_cached_creator(row)

        return self._execute(_op)

    def get_video_by_id(self, video_pk: int) -> PersistedVideo | None:
        sql = f"""
            SELECT {_VIDEO_SELECT_COLUMNS}
            FROM videos
            WHERE id = %s;
        """

        def _op() -> PersistedVideo | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (video_pk,))
                row = cur.fetchone()
                return _row_to_persisted_video(row) if row is not None else None

        return self._execute(_op)

    def get_video_by_telegram_message_id(
        self,
        telegram_message_id: int,
    ) -> PersistedVideo | None:
        sql = f"""
            SELECT {_VIDEO_SELECT_COLUMNS}
            FROM videos
            WHERE telegram_message_id = %s
            LIMIT 1;
        """

        def _op() -> PersistedVideo | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (telegram_message_id,))
                row = cur.fetchone()
                return _row_to_persisted_video(row) if row is not None else None

        return self._execute(_op)

    def get_format_by_id(self, format_id: int) -> FormatRecord | None:
        sql = """
            SELECT id, slug, name, archetype, hook_pattern,
                   barrier_to_entry, market_stage, first_seen_at, last_seen_at
            FROM formats
            WHERE id = %s;
        """

        def _op() -> FormatRecord | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (format_id,))
                row = cur.fetchone()
                return _row_to_format(row) if row is not None else None

        return self._execute(_op)

    def get_watch_target(self, target_id: int) -> WatchTarget | None:
        sql = """
            SELECT id, niche_id, platform, target_type, query_value, active,
                   noise_count, approved_count
            FROM watch_targets
            WHERE id = %s;
        """

        def _op() -> WatchTarget | None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (target_id,))
                row = cur.fetchone()
                return _row_to_watch_target(row) if row is not None else None

        return self._execute(_op)

    def list_unalerted_analyzed_videos(
        self,
        *,
        limit: int = 10,
    ) -> list[PersistedVideo]:
        sql = f"""
            SELECT {_VIDEO_SELECT_COLUMNS}
            FROM videos
            WHERE status = 'analyzed'
              AND is_ad_suspect = false
              AND is_one_off_luck = false
              AND alerted_at IS NULL
            ORDER BY analyzed_at DESC NULLS LAST, id ASC
            LIMIT %s;
        """

        def _op() -> list[PersistedVideo]:
            with self._conn.cursor() as cur:
                cur.execute(sql, (limit,))
                return [_row_to_persisted_video(row) for row in cur.fetchall()]

        return self._execute(_op)

    def mark_video_alerted(
        self,
        video_pk: int,
        *,
        alerted_at: datetime,
        telegram_message_id: int,
    ) -> None:
        sql = """
            UPDATE videos
            SET alerted_at = %s,
                telegram_message_id = %s,
                updated_at = now()
            WHERE id = %s;
        """

        def _op() -> None:
            with self._conn.cursor() as cur:
                cur.execute(sql, (_ensure_utc(alerted_at), telegram_message_id, video_pk))

        self._execute(_op)

    def update_video_status(
        self,
        video_pk: int,
        status: VideoStatus,
    ) -> PersistedVideo:
        sql = f"""
            UPDATE videos
            SET status = %s,
                updated_at = now()
            WHERE id = %s
            RETURNING {_VIDEO_SELECT_COLUMNS};
        """

        def _op() -> PersistedVideo:
            with self._conn.cursor() as cur:
                cur.execute(sql, (status.value, video_pk))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"Video id={video_pk} not found")
                return _row_to_persisted_video(row)

        return self._execute(_op)

    def record_feedback_event(
        self,
        *,
        video_id: int | None,
        watch_target_id: int | None,
        telegram_user_id: int,
        action: FeedbackAction,
        created_at: datetime,
    ) -> FeedbackEvent:
        insert_sql = """
            INSERT INTO feedback_events (
                video_id,
                watch_target_id,
                telegram_user_id,
                action,
                created_at
            )
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, video_id, watch_target_id, telegram_user_id, action, created_at;
        """
        created_utc = _ensure_utc(created_at)

        def _op() -> FeedbackEvent:
            with self._conn.cursor() as cur:
                cur.execute(
                    insert_sql,
                    (
                        video_id,
                        watch_target_id,
                        telegram_user_id,
                        action.value,
                        created_utc,
                    ),
                )
                event = _row_to_feedback_event(cur.fetchone())
                if watch_target_id is not None:
                    if action == FeedbackAction.APPROVE:
                        cur.execute(
                            "UPDATE watch_targets SET approved_count = approved_count + 1 WHERE id = %s;",
                            (watch_target_id,),
                        )
                    elif action == FeedbackAction.NOISE:
                        cur.execute(
                            "UPDATE watch_targets SET noise_count = noise_count + 1 WHERE id = %s;",
                            (watch_target_id,),
                        )
                return event

        return self._execute(_op)

    def deactivate_watch_target(self, target_id: int) -> WatchTarget:
        sql = """
            UPDATE watch_targets
            SET active = false
            WHERE id = %s
            RETURNING id, niche_id, platform, target_type, query_value, active,
                      noise_count, approved_count;
        """

        def _op() -> WatchTarget:
            with self._conn.cursor() as cur:
                cur.execute(sql, (target_id,))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"WatchTarget id={target_id} not found")
                return _row_to_watch_target(row)

        return self._execute(_op)

    def list_recent_scan_runs(self, *, limit: int = 5) -> list[ScanRunRecord]:
        sql = """
            SELECT id, trigger_type, niche_id, status,
                   items_scraped_pass1, items_enriched_pass2, outliers_flagged,
                   started_at, finished_at
            FROM scan_runs
            ORDER BY started_at DESC, id DESC
            LIMIT %s;
        """

        def _op() -> list[ScanRunRecord]:
            with self._conn.cursor() as cur:
                cur.execute(sql, (limit,))
                return [_row_to_scan_run(row) for row in cur.fetchall()]

        return self._execute(_op)

    def count_pending_outliers(self) -> int:
        sql = """
            SELECT count(*)
            FROM videos
            WHERE status = 'outlier'
              AND is_ad_suspect = false;
        """

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
                return int(row[0]) if row is not None else 0

        return self._execute(_op)

    def count_active_watch_targets(self) -> int:
        sql = """
            SELECT count(*)
            FROM watch_targets
            WHERE active = true;
        """

        def _op() -> int:
            with self._conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
                return int(row[0]) if row is not None else 0

        return self._execute(_op)


class InMemoryRepository:
    """In-memory repository enforcing the exact composite unique keys for offline tests."""

    def __init__(self) -> None:
        self._niche_seq = 0
        self._watch_target_seq = 0
        self._creator_seq = 0
        self._video_seq = 0
        self._format_seq = 0
        self._snapshot_seq = 0
        self._scan_run_seq = 0
        self._feedback_seq = 0

        self.niches: dict[int, NicheConfig] = {}
        self._niche_ids_by_slug: dict[str, int] = {}
        self.watch_targets: dict[tuple[int, Platform, TargetType, str], WatchTarget] = {}
        self.creators: dict[tuple[Platform, str], dict[str, Any]] = {}
        self.videos: dict[tuple[Platform, str], dict[str, Any]] = {}
        self.formats: dict[int, FormatRecord] = {}
        self._format_ids_by_slug: dict[str, int] = {}
        self.format_snapshots: dict[tuple[int, int, date], dict[str, Any]] = {}
        self.scan_runs: dict[int, dict[str, Any]] = {}
        self.feedback_events: list[FeedbackEvent] = []

    def add_niche(self, niche: NicheConfig) -> None:
        """Seed or update a niche configuration for offline tests."""
        self.niches[niche.id] = niche
        self._niche_ids_by_slug[niche.slug] = niche.id
        self._niche_seq = max(self._niche_seq, niche.id)

    def upsert_niche(self, seed: NicheSeed) -> NicheConfig:
        existing_id = self._niche_ids_by_slug.get(seed.slug)
        if existing_id is None:
            self._niche_seq += 1
            niche_id = self._niche_seq
        else:
            niche_id = existing_id
        niche = NicheConfig(
            id=niche_id,
            slug=seed.slug,
            name=seed.name,
            pool_type=seed.pool_type,
            min_views=seed.min_views,
            follower_min=seed.follower_min,
            follower_max=seed.follower_max,
            niche_median_views=seed.niche_median_views,
            recency_days=seed.recency_days,
            min_arbitrage_ratio=seed.min_arbitrage_ratio,
            min_engagement_rate=seed.min_engagement_rate,
            active=seed.active,
        )
        self.niches[niche_id] = niche
        self._niche_ids_by_slug[seed.slug] = niche_id
        return niche

    def upsert_watch_target(
        self,
        niche_id: int,
        seed: WatchTargetSeed,
    ) -> WatchTarget:
        key = (niche_id, seed.platform, seed.target_type, seed.query_value)
        existing = self.watch_targets.get(key)
        if existing is None:
            self._watch_target_seq += 1
            wt_id = self._watch_target_seq
            noise_count = 0
            approved_count = 0
        else:
            wt_id = existing.id
            noise_count = existing.noise_count
            approved_count = existing.approved_count
        wt = WatchTarget(
            id=wt_id,
            niche_id=niche_id,
            platform=seed.platform,
            target_type=seed.target_type,
            query_value=seed.query_value,
            active=seed.active,
            noise_count=noise_count,
            approved_count=approved_count,
        )
        self.watch_targets[key] = wt
        return wt

    def deactivate_niches_not_in(self, keep_slugs: Sequence[str]) -> int:
        keep_set = set(keep_slugs)
        deactivated = 0
        for niche_id, niche in list(self.niches.items()):
            if niche.active and niche.slug not in keep_set:
                self.niches[niche_id] = niche.model_copy(update={"active": False})
                deactivated += 1
        return deactivated

    def deactivate_watch_targets_not_in(self, keep_target_ids: Sequence[int]) -> int:
        keep_set = set(keep_target_ids)
        deactivated = 0
        for key, wt in list(self.watch_targets.items()):
            if wt.active and wt.id not in keep_set:
                self.watch_targets[key] = wt.model_copy(update={"active": False})
                deactivated += 1
        return deactivated

    def get_creator(
        self,
        platform: Platform,
        creator_id: str,
    ) -> CachedCreator | None:
        entry = self.creators.get((platform, creator_id))
        if entry is None:
            return None
        return CachedCreator(
            id=int(entry["id"]),
            platform=entry["platform"],
            creator_id=entry["creator_id"],
            handle=entry["handle"],
            follower_count=int(entry["follower_count"]),
            median_recent_views=entry["median_recent_views"],
            low_sample_baseline=bool(entry["low_sample_baseline"]),
            last_checked_at=entry["last_checked_at"],
        )

    def upsert_creator(
        self,
        profile: CreatorProfileSnapshot,
        baseline: BaselineResult,
    ) -> int:
        key = (profile.platform, profile.creator_id)
        existing = self.creators.get(key)
        if existing is None:
            self._creator_seq += 1
            creator_pk = self._creator_seq
        else:
            creator_pk = existing["id"]

        self.creators[key] = {
            "id": creator_pk,
            "platform": profile.platform,
            "creator_id": profile.creator_id,
            "handle": profile.handle,
            "follower_count": profile.follower_count,
            "median_recent_views": baseline.median_recent_views,
            "low_sample_baseline": baseline.low_sample_baseline,
            "last_checked_at": profile.fetched_at,
        }
        return creator_pk

    def upsert_video(self, record: ScoredVideoRecord) -> tuple[int, bool]:
        key = (record.platform, record.video_id)
        existing = self.videos.get(key)
        created = existing is None
        if created:
            self._video_seq += 1
            video_pk = self._video_seq
            is_one_off_luck = False
            analysis_payload = None
            analyzed_at = None
            alerted_at = None
            telegram_message_id = None
        else:
            video_pk = existing["id"]
            is_one_off_luck = existing.get("is_one_off_luck", False)
            analysis_payload = existing.get("analysis_payload")
            analyzed_at = existing.get("analyzed_at")
            alerted_at = existing.get("alerted_at")
            telegram_message_id = existing.get("telegram_message_id")
            prev_rec: ScoredVideoRecord = existing["record"]
            preserved_status = (
                prev_rec.status
                if prev_rec.status in (VideoStatus.ANALYZED, VideoStatus.APPROVED)
                else record.status
            )
            record = record.model_copy(
                update={
                    "watch_target_id": record.watch_target_id or prev_rec.watch_target_id,
                    "format_id": record.format_id or prev_rec.format_id,
                    "media_url": record.media_url or prev_rec.media_url,
                    "subtitle_url": record.subtitle_url or prev_rec.subtitle_url,
                    "execution_gap_score": (
                        record.execution_gap_score or prev_rec.execution_gap_score
                    ),
                    "transferability_score": (
                        record.transferability_score or prev_rec.transferability_score
                    ),
                    "recommended_play": (
                        record.recommended_play or prev_rec.recommended_play
                    ),
                    "status": preserved_status,
                }
            )

        self.videos[key] = {
            "id": video_pk,
            "record": record,
            "is_one_off_luck": is_one_off_luck,
            "analysis_payload": analysis_payload,
            "analyzed_at": analyzed_at,
            "alerted_at": alerted_at,
            "telegram_message_id": telegram_message_id,
        }
        return video_pk, created

    def upsert_format_snapshot(self, snapshot: FormatSnapshotRecord) -> int:
        key = (snapshot.format_id, snapshot.niche_id, snapshot.snapshot_date)
        existing = self.format_snapshots.get(key)
        if existing is None:
            self._snapshot_seq += 1
            snapshot_pk = self._snapshot_seq
        else:
            snapshot_pk = existing["id"]

        self.format_snapshots[key] = {
            "id": snapshot_pk,
            "snapshot": snapshot,
        }
        return snapshot_pk

    def create_scan_run(
        self,
        trigger_type: TriggerType,
        niche_id: int | None,
        started_at: datetime,
    ) -> int:
        self._scan_run_seq += 1
        scan_run_id = self._scan_run_seq
        self.scan_runs[scan_run_id] = {
            "id": scan_run_id,
            "trigger_type": trigger_type,
            "niche_id": niche_id,
            "status": ScanRunStatus.RUNNING,
            "items_scraped_pass1": 0,
            "items_enriched_pass2": 0,
            "outliers_flagged": 0,
            "started_at": started_at,
            "finished_at": None,
        }
        return scan_run_id

    def finish_scan_run(
        self,
        scan_run_id: int,
        *,
        status: ScanRunStatus,
        items_scraped_pass1: int,
        items_enriched_pass2: int,
        outliers_flagged: int,
        finished_at: datetime,
    ) -> None:
        run = self.scan_runs[scan_run_id]
        run.update(
            {
                "status": status,
                "items_scraped_pass1": items_scraped_pass1,
                "items_enriched_pass2": items_enriched_pass2,
                "outliers_flagged": outliers_flagged,
                "finished_at": finished_at,
            }
        )

    def get_niche(self, niche_id: int) -> NicheConfig:
        if niche_id not in self.niches:
            raise KeyError(f"Niche id={niche_id} not found")
        return self.niches[niche_id]

    def get_niche_by_slug(self, slug: str) -> NicheConfig:
        niche_id = self._niche_ids_by_slug.get(slug)
        if niche_id is None:
            raise KeyError(f"Niche slug={slug!r} not found")
        return self.niches[niche_id]

    def list_watch_targets(
        self,
        niche_id: int,
        *,
        active_only: bool = True,
    ) -> list[WatchTarget]:
        targets = [
            wt
            for wt in self.watch_targets.values()
            if wt.niche_id == niche_id and (not active_only or wt.active)
        ]
        targets.sort(key=lambda wt: wt.id)
        return targets

    def list_active_target_niches(self) -> list[NicheConfig]:
        return sorted(
            (
                niche
                for niche in self.niches.values()
                if niche.pool_type == PoolType.TARGET and niche.active
            ),
            key=lambda n: n.id,
        )

    def _entry_to_persisted_video(self, entry: dict[str, Any]) -> PersistedVideo:
        rec: ScoredVideoRecord = entry["record"]
        return PersistedVideo(
            id=int(entry["id"]),
            platform=rec.platform,
            video_id=rec.video_id,
            creator_fk=rec.creator_fk,
            niche_id=rec.niche_id,
            watch_target_id=rec.watch_target_id,
            format_id=rec.format_id,
            views=rec.views,
            likes=rec.likes,
            comments=rec.comments,
            shares=rec.shares,
            posted_at=rec.posted_at,
            raw_url=rec.raw_url,
            media_url=rec.media_url,
            subtitle_url=rec.subtitle_url,
            arbitrage_ratio=rec.arbitrage_ratio,
            niche_relative_ratio=rec.niche_relative_ratio,
            is_ad_suspect=rec.is_ad_suspect,
            execution_gap_score=rec.execution_gap_score,
            transferability_score=rec.transferability_score,
            recommended_play=rec.recommended_play,
            status=rec.status,
            is_one_off_luck=bool(entry.get("is_one_off_luck", False)),
            analysis_payload=entry.get("analysis_payload"),
            analyzed_at=entry.get("analyzed_at"),
            alerted_at=entry.get("alerted_at"),
            telegram_message_id=entry.get("telegram_message_id"),
        )

    def list_eligible_outliers(
        self,
        *,
        niche_id: int | None = None,
        limit: int = 50,
    ) -> list[PersistedVideo]:
        eligible: list[PersistedVideo] = []
        for entry in self.videos.values():
            rec: ScoredVideoRecord = entry["record"]
            if rec.status != VideoStatus.OUTLIER or rec.is_ad_suspect:
                continue
            if niche_id is not None and rec.niche_id != niche_id:
                continue
            eligible.append(self._entry_to_persisted_video(entry))
        eligible.sort(key=lambda v: (-v.posted_at.timestamp(), v.id))
        return eligible[:limit]

    def list_formats(self) -> list[FormatRecord]:
        return sorted(self.formats.values(), key=lambda f: f.id)

    def create_format(
        self,
        *,
        slug: str,
        name: str,
        archetype: str,
        hook_pattern: str | None,
        barrier_to_entry: BarrierToEntry,
        market_stage: MarketStage,
        seen_at: datetime,
    ) -> FormatRecord:
        if slug in self._format_ids_by_slug:
            raise ValueError(f"Duplicate format slug: {slug!r}")
        self._format_seq += 1
        seen_utc = _ensure_utc(seen_at)
        record = FormatRecord(
            id=self._format_seq,
            slug=slug,
            name=name,
            archetype=archetype,
            hook_pattern=hook_pattern,
            barrier_to_entry=barrier_to_entry,
            market_stage=market_stage,
            first_seen_at=seen_utc,
            last_seen_at=seen_utc,
        )
        self.formats[record.id] = record
        self._format_ids_by_slug[slug] = record.id
        return record

    def touch_format(
        self,
        format_id: int,
        *,
        seen_at: datetime,
        barrier_to_entry: BarrierToEntry | None = None,
    ) -> FormatRecord:
        existing = self.formats.get(format_id)
        if existing is None:
            raise KeyError(f"Format id={format_id} not found")
        seen_utc = _ensure_utc(seen_at)
        next_barrier = existing.barrier_to_entry
        if (
            existing.barrier_to_entry == BarrierToEntry.UNKNOWN
            and barrier_to_entry is not None
        ):
            next_barrier = barrier_to_entry
        updated = existing.model_copy(
            update={
                "last_seen_at": max(existing.last_seen_at, seen_utc),
                "barrier_to_entry": next_barrier,
            }
        )
        self.formats[format_id] = updated
        return updated

    def update_format_market_stage(
        self,
        format_id: int,
        market_stage: MarketStage,
        *,
        last_seen_at: datetime | None = None,
    ) -> FormatRecord:
        existing = self.formats.get(format_id)
        if existing is None:
            raise KeyError(f"Format id={format_id} not found")
        next_last_seen = existing.last_seen_at
        if last_seen_at is not None:
            next_last_seen = max(existing.last_seen_at, _ensure_utc(last_seen_at))
        updated = existing.model_copy(
            update={
                "market_stage": market_stage,
                "last_seen_at": next_last_seen,
            }
        )
        self.formats[format_id] = updated
        return updated

    def save_video_analysis(
        self,
        video_pk: int,
        update: VideoAnalysisUpdate,
    ) -> None:
        for entry in self.videos.values():
            if entry["id"] == video_pk:
                rec: ScoredVideoRecord = entry["record"]
                entry["record"] = rec.model_copy(
                    update={
                        "format_id": update.format_id,
                        "execution_gap_score": update.execution_gap_score,
                        "transferability_score": update.transferability_score,
                        "recommended_play": update.recommended_play,
                        "status": update.status,
                    }
                )
                entry["is_one_off_luck"] = update.is_one_off_luck
                entry["analysis_payload"] = update.analysis_payload
                entry["analyzed_at"] = update.analyzed_at
                return
        raise KeyError(f"Video id={video_pk} not found")

    def list_format_videos_in_window(
        self,
        format_id: int,
        niche_id: int,
        *,
        since: datetime,
        until: datetime,
    ) -> list[PersistedVideo]:
        since_utc = _ensure_utc(since)
        until_utc = _ensure_utc(until)
        results: list[PersistedVideo] = []
        for entry in self.videos.values():
            rec: ScoredVideoRecord = entry["record"]
            if (
                rec.format_id == format_id
                and rec.niche_id == niche_id
                and not rec.is_ad_suspect
                and rec.status in (VideoStatus.ANALYZED, VideoStatus.APPROVED)
                and since_utc <= rec.posted_at <= until_utc
            ):
                results.append(self._entry_to_persisted_video(entry))
        results.sort(key=lambda v: (-v.posted_at.timestamp(), v.id))
        return results

    def get_previous_format_snapshot(
        self,
        format_id: int,
        niche_id: int,
        *,
        before_date: date,
    ) -> FormatSnapshotRecord | None:
        candidates = [
            entry["snapshot"]
            for (f_id, n_id, snap_date), entry in self.format_snapshots.items()
            if f_id == format_id and n_id == niche_id and snap_date < before_date
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.snapshot_date)

    def list_latest_format_snapshots(
        self,
        format_id: int,
    ) -> list[FormatSnapshotRecord]:
        latest_by_niche: dict[int, FormatSnapshotRecord] = {}
        for (f_id, n_id, _snap_date), entry in self.format_snapshots.items():
            if f_id != format_id:
                continue
            snap: FormatSnapshotRecord = entry["snapshot"]
            prev = latest_by_niche.get(n_id)
            if prev is None or snap.snapshot_date > prev.snapshot_date:
                latest_by_niche[n_id] = snap
        return [latest_by_niche[n_id] for n_id in sorted(latest_by_niche)]

    def list_active_niches(self) -> list[NicheConfig]:
        return sorted(
            (niche for niche in self.niches.values() if niche.active),
            key=lambda n: n.id,
        )

    def get_creator_by_id(self, creator_pk: int) -> CachedCreator:
        for entry in self.creators.values():
            if int(entry["id"]) == creator_pk:
                return CachedCreator(
                    id=int(entry["id"]),
                    platform=entry["platform"],
                    creator_id=entry["creator_id"],
                    handle=entry["handle"],
                    follower_count=int(entry["follower_count"]),
                    median_recent_views=entry["median_recent_views"],
                    low_sample_baseline=bool(entry["low_sample_baseline"]),
                    last_checked_at=entry["last_checked_at"],
                )
        raise KeyError(f"Creator id={creator_pk} not found")

    def get_video_by_id(self, video_pk: int) -> PersistedVideo | None:
        for entry in self.videos.values():
            if int(entry["id"]) == video_pk:
                return self._entry_to_persisted_video(entry)
        return None

    def get_video_by_telegram_message_id(
        self,
        telegram_message_id: int,
    ) -> PersistedVideo | None:
        for entry in self.videos.values():
            if entry.get("telegram_message_id") == telegram_message_id:
                return self._entry_to_persisted_video(entry)
        return None

    def get_format_by_id(self, format_id: int) -> FormatRecord | None:
        return self.formats.get(format_id)

    def get_watch_target(self, target_id: int) -> WatchTarget | None:
        for wt in self.watch_targets.values():
            if wt.id == target_id:
                return wt
        return None

    def list_unalerted_analyzed_videos(
        self,
        *,
        limit: int = 10,
    ) -> list[PersistedVideo]:
        eligible: list[PersistedVideo] = []
        for entry in self.videos.values():
            rec: ScoredVideoRecord = entry["record"]
            if (
                rec.status == VideoStatus.ANALYZED
                and not rec.is_ad_suspect
                and not bool(entry.get("is_one_off_luck", False))
                and entry.get("alerted_at") is None
            ):
                eligible.append(self._entry_to_persisted_video(entry))
        eligible.sort(
            key=lambda v: (
                -(v.analyzed_at.timestamp() if v.analyzed_at is not None else 0.0),
                v.id,
            )
        )
        return eligible[:limit]

    def mark_video_alerted(
        self,
        video_pk: int,
        *,
        alerted_at: datetime,
        telegram_message_id: int,
    ) -> None:
        for entry in self.videos.values():
            if int(entry["id"]) == video_pk:
                entry["alerted_at"] = _ensure_utc(alerted_at)
                entry["telegram_message_id"] = telegram_message_id
                return
        raise KeyError(f"Video id={video_pk} not found")

    def update_video_status(
        self,
        video_pk: int,
        status: VideoStatus,
    ) -> PersistedVideo:
        for entry in self.videos.values():
            if int(entry["id"]) == video_pk:
                rec: ScoredVideoRecord = entry["record"]
                entry["record"] = rec.model_copy(update={"status": status})
                return self._entry_to_persisted_video(entry)
        raise KeyError(f"Video id={video_pk} not found")

    def record_feedback_event(
        self,
        *,
        video_id: int | None,
        watch_target_id: int | None,
        telegram_user_id: int,
        action: FeedbackAction,
        created_at: datetime,
    ) -> FeedbackEvent:
        if video_id is None and watch_target_id is None:
            raise ValueError("Either video_id or watch_target_id must be provided")
        self._feedback_seq += 1
        event = FeedbackEvent(
            id=self._feedback_seq,
            video_id=video_id,
            watch_target_id=watch_target_id,
            telegram_user_id=telegram_user_id,
            action=action,
            created_at=_ensure_utc(created_at),
        )
        self.feedback_events.append(event)
        if watch_target_id is not None:
            for key, wt in list(self.watch_targets.items()):
                if wt.id == watch_target_id:
                    if action == FeedbackAction.APPROVE:
                        self.watch_targets[key] = wt.model_copy(
                            update={"approved_count": wt.approved_count + 1}
                        )
                    elif action == FeedbackAction.NOISE:
                        self.watch_targets[key] = wt.model_copy(
                            update={"noise_count": wt.noise_count + 1}
                        )
                    break
        return event

    def deactivate_watch_target(self, target_id: int) -> WatchTarget:
        for key, wt in list(self.watch_targets.items()):
            if wt.id == target_id:
                updated = wt.model_copy(update={"active": False})
                self.watch_targets[key] = updated
                return updated
        raise KeyError(f"WatchTarget id={target_id} not found")

    def list_recent_scan_runs(self, *, limit: int = 5) -> list[ScanRunRecord]:
        records = [
            ScanRunRecord(
                id=int(run["id"]),
                trigger_type=run["trigger_type"],
                niche_id=run["niche_id"],
                status=run["status"],
                items_scraped_pass1=int(run["items_scraped_pass1"]),
                items_enriched_pass2=int(run["items_enriched_pass2"]),
                outliers_flagged=int(run["outliers_flagged"]),
                started_at=run["started_at"],
                finished_at=run["finished_at"],
            )
            for run in self.scan_runs.values()
        ]
        records.sort(key=lambda r: (-r.started_at.timestamp(), -r.id))
        return records[:limit]

    def count_pending_outliers(self) -> int:
        return sum(
            1
            for entry in self.videos.values()
            if entry["record"].status == VideoStatus.OUTLIER
            and not entry["record"].is_ad_suspect
        )

    def count_active_watch_targets(self) -> int:
        return sum(1 for wt in self.watch_targets.values() if wt.active)
