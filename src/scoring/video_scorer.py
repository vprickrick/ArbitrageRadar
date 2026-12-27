"""Deterministic per-niche video gating, arbitrage ratios, and ad-boost heuristics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.models.domain import (
    BaselineResult,
    CreatorProfileSnapshot,
    NicheConfig,
    PoolType,
    RawCandidateVideo,
    RecommendedPlay,
    VideoScore,
    VideoStatus,
)
from src.scoring.baseline import compute_creator_baseline

# When a platform omits share counts (e.g. Instagram Reels without `sharesCount`),
# scale the niche's combined `(comments + shares) / views` floor to a comments-only floor
# because shares typically account for ~70-80% of combined comment+share engagement.
COMMENTS_ONLY_ENGAGEMENT_FLOOR_RATIO = 0.25


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def score_video(
    video: RawCandidateVideo,
    creator: CreatorProfileSnapshot,
    niche_config: NicheConfig,
    *,
    baseline: BaselineResult | None = None,
    reference_time: datetime | None = None,
    comments_only_engagement_factor: float = COMMENTS_ONLY_ENGAGEMENT_FLOOR_RATIO,
) -> VideoScore:
    """Score a candidate video purely from creator baseline and per-niche thresholds.

    - Enforces per-niche follower band (`follower_min <= followers <= follower_max`),
      view floor (`views >= min_views`), and recency window (`recency_days`).
    - Clamps denominators to `>= 1` so ratios never divide by zero.
    - Flags `is_ad_suspect` when sponsored metadata is set OR engagement rate
      falls below the niche threshold:
      * When shares are available (`video.shares is not None and video.shares_available`),
        evaluates `(comments + shares) / max(views, 1)` against `niche_config.min_engagement_rate`.
      * When shares are omitted by the platform (`video.shares is None` or
        `not video.shares_available`, e.g. Instagram without `sharesCount`), evaluates
        `comments / max(views, 1)` against the calibrated comments-only fallback floor
        `niche_config.min_engagement_rate * comments_only_engagement_factor`.
    - When `reference_time` is omitted, deterministically uses `creator.fetched_at`.
    """
    if not (0.0 < comments_only_engagement_factor <= 1.0):
        raise ValueError("comments_only_engagement_factor must be in (0.0, 1.0]")

    resolved_baseline = (
        baseline
        if baseline is not None
        else compute_creator_baseline(creator.recent_views)
    )
    ref_utc = _to_utc(reference_time if reference_time is not None else creator.fetched_at)
    cutoff = ref_utc - timedelta(days=niche_config.recency_days)

    rejection_reasons: list[str] = []
    if creator.follower_count < niche_config.follower_min:
        rejection_reasons.append("below_follower_min")
    if creator.follower_count > niche_config.follower_max:
        rejection_reasons.append("above_follower_max")
    if video.views < niche_config.min_views:
        rejection_reasons.append("below_min_views")
    if video.posted_at < cutoff:
        rejection_reasons.append("outside_recency_window")

    baseline_denominator = max(
        creator.follower_count,
        resolved_baseline.median_recent_views,
        1,
    )
    arbitrage_ratio = video.views / baseline_denominator
    niche_relative_ratio = video.views / max(niche_config.niche_median_views, 1)

    shares_missing = video.shares is None or not video.shares_available
    if shares_missing:
        engagement_rate = video.comments / max(video.views, 1)
        effective_min_engagement_rate = (
            niche_config.min_engagement_rate * comments_only_engagement_factor
        )
    else:
        assert video.shares is not None
        engagement_rate = (video.comments + video.shares) / max(video.views, 1)
        effective_min_engagement_rate = niche_config.min_engagement_rate

    ad_suspect_reasons: list[str] = []
    if video.is_sponsored:
        ad_suspect_reasons.append("sponsored_flag")
    if engagement_rate < effective_min_engagement_rate:
        ad_suspect_reasons.append("low_engagement_rate")
    is_ad_suspect = bool(ad_suspect_reasons)

    passed_gates = len(rejection_reasons) == 0
    suggested_pool_play: RecommendedPlay | None = None

    if not passed_gates or is_ad_suspect:
        status = VideoStatus.NOISE
    elif arbitrage_ratio >= niche_config.min_arbitrage_ratio:
        status = VideoStatus.OUTLIER
        suggested_pool_play = (
            RecommendedPlay.PLAY1_OUTEXECUTE
            if niche_config.pool_type == PoolType.TARGET
            else RecommendedPlay.PLAY2_PORT
        )
    else:
        status = VideoStatus.CANDIDATE

    return VideoScore(
        passed_gates=passed_gates,
        rejection_reasons=tuple(rejection_reasons),
        arbitrage_ratio=arbitrage_ratio,
        niche_relative_ratio=niche_relative_ratio,
        engagement_rate=engagement_rate,
        is_ad_suspect=is_ad_suspect,
        ad_suspect_reasons=tuple(ad_suspect_reasons),
        status=status,
        suggested_pool_play=suggested_pool_play,
    )
