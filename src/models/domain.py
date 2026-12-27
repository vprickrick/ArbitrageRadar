"""Strict Pydantic v2 domain models and enums."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_utc(value: datetime) -> datetime:
    """Normalize datetimes to timezone-aware UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class Platform(StrEnum):
    TIKTOK = "tiktok"
    INSTAGRAM = "instagram"
    YOUTUBE_SHORTS = "youtube_shorts"


class PoolType(StrEnum):
    TARGET = "target"
    DONOR = "donor"


class TargetType(StrEnum):
    KEYWORD = "keyword"
    HASHTAG = "hashtag"
    SOUND = "sound"
    CREATOR = "creator"


class BarrierToEntry(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class MarketStage(StrEnum):
    UNVERIFIED = "unverified"
    EARLY_ARBITRAGE = "early_arbitrage"
    PEAKING = "peaking"
    SATURATED = "saturated"


class VideoStatus(StrEnum):
    CANDIDATE = "candidate"
    OUTLIER = "outlier"
    ANALYZED = "analyzed"
    APPROVED = "approved"
    NOISE = "noise"


class RecommendedPlay(StrEnum):
    PLAY1_OUTEXECUTE = "play1_outexecute"
    PLAY2_PORT = "play2_port"
    PLAY3_SCALE = "play3_scale"


class TriggerType(StrEnum):
    SCHEDULED = "scheduled"
    MANUAL = "manual"


class ScanRunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


class FeedbackAction(StrEnum):
    APPROVE = "approve"
    NOISE = "noise"
    MUTE_TARGET = "mute_target"


class StrictDomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NicheConfig(StrictDomainModel):
    """Per-niche relative scoring thresholds (loaded from `niches` or test fixtures)."""

    id: int = Field(ge=1)
    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)
    pool_type: PoolType
    min_views: int = Field(ge=0)
    follower_min: int = Field(ge=0)
    follower_max: int = Field(ge=0)
    niche_median_views: int = Field(ge=1)
    recency_days: int = Field(gt=0)
    min_arbitrage_ratio: float = Field(gt=0.0)
    min_engagement_rate: float = Field(ge=0.0, le=1.0)
    active: bool = True

    @model_validator(mode="after")
    def _validate_follower_band(self) -> NicheConfig:
        if self.follower_max < self.follower_min:
            raise ValueError("follower_max must be >= follower_min")
        return self


class WatchTarget(StrictDomainModel):
    """Discovery query bound to a niche and platform."""

    id: int = Field(ge=1)
    niche_id: int = Field(ge=1)
    platform: Platform
    target_type: TargetType
    query_value: str = Field(min_length=1)
    active: bool = True
    noise_count: int = Field(default=0, ge=0)
    approved_count: int = Field(default=0, ge=0)


class RawCandidateVideo(StrictDomainModel):
    """Normalized Pass-1 video payload across TikTok and Instagram."""

    platform: Platform
    video_id: str = Field(min_length=1)
    creator_id: str = Field(min_length=1)
    creator_handle: str = Field(min_length=1)
    creator_follower_count: int | None = Field(default=None, ge=0)
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    shares: int | None = Field(default=0, ge=0)
    shares_available: bool = True
    posted_at: datetime
    raw_url: str = Field(min_length=1)
    caption: str = ""
    hashtags: tuple[str, ...] = ()
    mentions: tuple[str, ...] = ()
    sound_id: str | None = None
    search_input: str | None = None
    is_sponsored: bool = False
    media_type: str = "video"
    media_url: str | None = None
    subtitle_url: str | None = None

    @field_validator("posted_at")
    @classmethod
    def _normalize_posted_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _sync_shares_availability(self) -> RawCandidateVideo:
        if self.shares is None and self.shares_available:
            object.__setattr__(self, "shares_available", False)
        return self


class CreatorProfileSnapshot(StrictDomainModel):
    """Normalized Pass-2 creator profile and recent post view history."""

    platform: Platform
    creator_id: str = Field(min_length=1)
    handle: str = Field(min_length=1)
    follower_count: int = Field(ge=0)
    recent_views: tuple[int, ...] = ()
    fetched_at: datetime

    @field_validator("recent_views")
    @classmethod
    def _validate_recent_views(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        for view_count in values:
            if view_count < 0:
                raise ValueError("recent_views entries must be non-negative")
        return values

    @field_validator("fetched_at")
    @classmethod
    def _normalize_fetched_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class BaselineResult(StrictDomainModel):
    """Deterministic creator baseline output from `compute_creator_baseline`."""

    median_recent_views: int = Field(ge=0)
    sample_size: int = Field(ge=0)
    excluded_outliers: int = Field(ge=0)
    low_sample_baseline: bool


class VideoScore(StrictDomainModel):
    """Deterministic scoring output from `score_video`."""

    passed_gates: bool
    rejection_reasons: tuple[str, ...]
    arbitrage_ratio: float = Field(ge=0.0)
    niche_relative_ratio: float = Field(ge=0.0)
    engagement_rate: float = Field(ge=0.0)
    is_ad_suspect: bool
    ad_suspect_reasons: tuple[str, ...]
    status: VideoStatus
    suggested_pool_play: RecommendedPlay | None = None


class FormatSnapshotMetrics(StrictDomainModel):
    """Aggregate 7-day format metrics input to `classify_market_stage`."""

    unique_creators_7d: int = Field(ge=0)
    outlier_videos_7d: int = Field(ge=0)
    median_views_7d: int = Field(ge=0)


class FormatSnapshotRecord(StrictDomainModel):
    """Persistence payload for `format_snapshots`."""

    format_id: int = Field(ge=1)
    niche_id: int = Field(ge=1)
    snapshot_date: date
    unique_creators_7d: int = Field(ge=0)
    outlier_videos_7d: int = Field(ge=0)
    median_views_7d: int = Field(ge=0)
    market_stage: MarketStage


class ScoredVideoRecord(StrictDomainModel):
    """Persistence payload for `videos`."""

    platform: Platform
    video_id: str = Field(min_length=1)
    creator_fk: int = Field(ge=1)
    niche_id: int = Field(ge=1)
    watch_target_id: int | None = Field(default=None, ge=1)
    format_id: int | None = Field(default=None, ge=1)
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    shares: int = Field(ge=0)
    posted_at: datetime
    raw_url: str = Field(min_length=1)
    media_url: str | None = None
    subtitle_url: str | None = None
    arbitrage_ratio: float = Field(ge=0.0)
    niche_relative_ratio: float = Field(ge=0.0)
    is_ad_suspect: bool
    execution_gap_score: int | None = Field(default=None, ge=1, le=10)
    transferability_score: int | None = Field(default=None, ge=1, le=10)
    recommended_play: RecommendedPlay | None = None
    status: VideoStatus

    @field_validator("posted_at")
    @classmethod
    def _normalize_posted_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _sync_shares_availability(self) -> RawCandidateVideo:
        if self.shares is None and self.shares_available:
            object.__setattr__(self, "shares_available", False)
        return self


class FormatRecord(StrictDomainModel):
    """Persisted format row from `formats`."""

    id: int = Field(ge=1)
    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)
    archetype: str = Field(min_length=1)
    hook_pattern: str | None = None
    barrier_to_entry: BarrierToEntry = BarrierToEntry.UNKNOWN
    market_stage: MarketStage = MarketStage.UNVERIFIED
    first_seen_at: datetime
    last_seen_at: datetime

    @field_validator("first_seen_at", "last_seen_at")
    @classmethod
    def _normalize_seen_timestamps(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class PersistedVideo(StrictDomainModel):
    """Hydrated row from `videos` used by Phase 2 analysis and snapshot workers."""

    id: int = Field(ge=1)
    platform: Platform
    video_id: str = Field(min_length=1)
    creator_fk: int = Field(ge=1)
    niche_id: int = Field(ge=1)
    watch_target_id: int | None = Field(default=None, ge=1)
    format_id: int | None = Field(default=None, ge=1)
    views: int = Field(ge=0)
    likes: int = Field(ge=0)
    comments: int = Field(ge=0)
    shares: int = Field(ge=0)
    posted_at: datetime
    raw_url: str = Field(min_length=1)
    media_url: str | None = None
    subtitle_url: str | None = None
    arbitrage_ratio: float | None = Field(default=None, ge=0.0)
    niche_relative_ratio: float | None = Field(default=None, ge=0.0)
    is_ad_suspect: bool = False
    execution_gap_score: int | None = Field(default=None, ge=1, le=10)
    transferability_score: int | None = Field(default=None, ge=1, le=10)
    recommended_play: RecommendedPlay | None = None
    status: VideoStatus
    is_one_off_luck: bool = False
    analysis_payload: dict[str, Any] | None = None
    analyzed_at: datetime | None = None
    alerted_at: datetime | None = None
    telegram_message_id: int | None = None

    @field_validator("posted_at")
    @classmethod
    def _normalize_posted_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _sync_shares_availability(self) -> RawCandidateVideo:
        if self.shares is None and self.shares_available:
            object.__setattr__(self, "shares_available", False)
        return self

    @field_validator("analyzed_at", "alerted_at")
    @classmethod
    def _normalize_optional_utc(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value) if value is not None else None


class VideoAnalysisUpdate(StrictDomainModel):
    """Phase 2 persistence payload written back to `videos` after LLM analysis."""

    format_id: int | None = Field(default=None, ge=1)
    execution_gap_score: int | None = Field(default=None, ge=1, le=10)
    transferability_score: int | None = Field(default=None, ge=1, le=10)
    recommended_play: RecommendedPlay | None = None
    status: VideoStatus
    is_one_off_luck: bool = False
    analysis_payload: dict[str, Any]
    analyzed_at: datetime

    @field_validator("analyzed_at")
    @classmethod
    def _normalize_analyzed_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class CachedCreator(StrictDomainModel):
    """Persisted row from `creators` used for Pass-2 cache TTL checks."""

    id: int = Field(ge=1)
    platform: Platform
    creator_id: str = Field(min_length=1)
    handle: str = Field(min_length=1)
    follower_count: int = Field(ge=0)
    median_recent_views: int | None = Field(default=None, ge=0)
    low_sample_baseline: bool = False
    last_checked_at: datetime | None = None

    @field_validator("last_checked_at")
    @classmethod
    def _normalize_last_checked_at(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value) if value is not None else None


class WatchTargetSeed(StrictDomainModel):
    """YAML seed entry for `watch_targets`."""

    platform: Platform
    target_type: TargetType
    query_value: str = Field(min_length=1)
    active: bool = True


class NicheSeed(StrictDomainModel):
    """YAML seed entry for `niches` and its child `watch_targets`."""

    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)
    pool_type: PoolType
    min_views: int = Field(ge=0)
    follower_min: int = Field(ge=0)
    follower_max: int = Field(ge=0)
    niche_median_views: int = Field(ge=1)
    recency_days: int = Field(gt=0)
    min_arbitrage_ratio: float = Field(gt=0.0)
    min_engagement_rate: float = Field(ge=0.0, le=1.0)
    active: bool = True
    watch_targets: tuple[WatchTargetSeed, ...] = ()

    @model_validator(mode="after")
    def _validate_follower_band(self) -> NicheSeed:
        if self.follower_max < self.follower_min:
            raise ValueError("follower_max must be >= follower_min")
        return self


class ScanRunSummary(StrictDomainModel):
    """Summary returned after a 2-pass niche scan completes."""

    scan_run_id: int = Field(ge=1)
    niche_id: int = Field(ge=1)
    trigger_type: TriggerType
    status: ScanRunStatus
    items_scraped_pass1: int = Field(ge=0)
    skipped_non_video: int = Field(default=0, ge=0)
    skipped_slideshows: int = Field(default=0, ge=0)
    pass1_dropped_views: int = Field(default=0, ge=0)
    pass1_dropped_recency: int = Field(default=0, ge=0)
    pass1_survivors: int = Field(default=0, ge=0)
    items_enriched_pass2: int = Field(ge=0)
    pass2_creators_fetched: int = Field(default=0, ge=0)
    pass2_creators_cached_skipped: int = Field(default=0, ge=0)
    pass2_creators_capped: int = Field(default=0, ge=0)
    pass2_creators_failed: int = Field(default=0, ge=0)
    pass2_rejected_follower_min: int = Field(default=0, ge=0)
    pass2_rejected_follower_max: int = Field(default=0, ge=0)
    pass2_ad_suspect: int = Field(default=0, ge=0)
    pass2_below_arbitrage_ratio: int = Field(default=0, ge=0)
    outliers_flagged: int = Field(ge=0)
    videos_inserted: int = Field(ge=0)
    videos_updated: int = Field(ge=0)
    started_at: datetime
    finished_at: datetime


class FeedbackEvent(StrictDomainModel):
    """Persisted operator feedback audit row from `feedback_events`."""

    id: int = Field(ge=1)
    video_id: int | None = Field(default=None, ge=1)
    watch_target_id: int | None = Field(default=None, ge=1)
    telegram_user_id: int
    action: FeedbackAction
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class ScanRunRecord(StrictDomainModel):
    """Persisted row from `scan_runs` used for `/status` reporting."""

    id: int = Field(ge=1)
    trigger_type: TriggerType
    niche_id: int | None = Field(default=None, ge=1)
    status: ScanRunStatus
    items_scraped_pass1: int = Field(ge=0)
    items_enriched_pass2: int = Field(ge=0)
    outliers_flagged: int = Field(ge=0)
    started_at: datetime
    finished_at: datetime | None = None

    @field_validator("started_at")
    @classmethod
    def _normalize_started_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("finished_at")
    @classmethod
    def _normalize_finished_at(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value) if value is not None else None


class DigestCandidate(StrictDomainModel):
    """Hydrated analyzed outlier ready for Telegram digest formatting and delivery."""

    video: PersistedVideo
    niche: NicheConfig
    creator: CachedCreator
    format_record: FormatRecord | None = None
    latest_snapshot: FormatSnapshotRecord | None = None


class FormatLeaderboardEntry(StrictDomainModel):
    """Format summary paired with latest 7-day metrics for `/formats`."""

    format_record: FormatRecord
    unique_creators_7d: int = Field(default=0, ge=0)
    outlier_videos_7d: int = Field(default=0, ge=0)
    median_views_7d: int = Field(default=0, ge=0)
    market_stage: MarketStage
