"""2-pass ingestion orchestrator: Pass 1 filter -> Pass 2 enrich survivors -> score -> persist."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from src.db.repository import Repository
from src.models.domain import (
    BaselineResult,
    CreatorProfileSnapshot,
    NicheConfig,
    Platform,
    RawCandidateVideo,
    ScanRunStatus,
    ScanRunSummary,
    ScoredVideoRecord,
    TriggerType,
    VideoStatus,
    WatchTarget,
)
from src.scoring.baseline import compute_creator_baseline
from src.scoring.video_scorer import score_video
from src.scrapers.apify_adapter import ApifyAuthError, Pass2BudgetExceededError
from src.scrapers.base import ScraperAdapter

logger = logging.getLogger(__name__)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def run_niche_scan(
    niche: NicheConfig,
    targets: list[WatchTarget],
    adapter: ScraperAdapter,
    repo: Repository,
    *,
    trigger_type: TriggerType = TriggerType.MANUAL,
    reference_time: datetime,
    baseline_limit: int = 15,
    max_candidates: int | None = None,
    max_creators_pass2: int | None = None,
    creator_cache_hours: int = 24,
) -> ScanRunSummary:
    """Execute a full 2-pass scan for one niche with budget & cache guardrails.

    Invariant #5 enforcement:
    - Pass 1 pulls lightweight candidates per active WatchTarget (capped by `max_candidates`
      when set) and filters strictly by `niche.min_views` and `niche.recency_days`.
    - Pass 2 skips creators already cached in `creators` within `creator_cache_hours`,
      enforces `max_creators_pass2` live fetches when set, and fetches recent post histories
      ONLY for unique creators of Pass-1 survivors.
    - All scoring happens deterministically before persistence; `recommended_play`
      is left `None` until Phase 2 LLM analysis.
    """
    ref_utc = _ensure_utc(reference_time)
    since_utc = ref_utc - timedelta(days=niche.recency_days)
    cache_cutoff = (
        ref_utc - timedelta(hours=creator_cache_hours)
        if creator_cache_hours > 0
        else None
    )

    scan_run_id = repo.create_scan_run(
        trigger_type=trigger_type,
        niche_id=niche.id,
        started_at=ref_utc,
    )

    items_scraped_pass1 = 0
    skipped_non_video = 0
    skipped_slideshows = 0
    pass1_dropped_views = 0
    pass1_dropped_recency = 0
    pass1_survivors_count = 0
    items_enriched_pass2 = 0
    pass2_creators_fetched = 0
    pass2_creators_cached_skipped = 0
    pass2_creators_capped = 0
    pass2_creators_failed = 0
    pass2_rejected_follower_min = 0
    pass2_rejected_follower_max = 0
    pass2_ad_suspect = 0
    pass2_below_arbitrage_ratio = 0
    outliers_flagged = 0
    videos_inserted = 0
    videos_updated = 0

    try:
        # Pass 1: fetch (optionally capped) and deduplicate in-batch by (platform, video_id)
        deduped_pass1: dict[tuple[Platform, str], RawCandidateVideo] = {}
        deduped_pass1_targets: dict[tuple[Platform, str], int] = {}
        for target in targets:
            if not target.active or target.niche_id != niche.id:
                continue
            non_video_before = int(getattr(adapter, "skipped_non_video_count", 0))
            slideshows_before = int(getattr(adapter, "skipped_slideshow_count", 0))
            stale_before = int(getattr(adapter, "skipped_stale_count", 0))
            fetched = adapter.fetch_candidates(target, since=since_utc)
            skipped_non_video += max(
                int(getattr(adapter, "skipped_non_video_count", 0)) - non_video_before,
                0,
            )
            skipped_slideshows += max(
                int(getattr(adapter, "skipped_slideshow_count", 0)) - slideshows_before,
                0,
            )
            pass1_dropped_recency += max(
                int(getattr(adapter, "skipped_stale_count", 0)) - stale_before,
                0,
            )
            if max_candidates is not None:
                fetched = fetched[:max_candidates]
            items_scraped_pass1 += len(fetched)
            for candidate in fetched:
                key = (candidate.platform, candidate.video_id)
                deduped_pass1[key] = candidate
                deduped_pass1_targets.setdefault(key, target.id)

        # Pass-1 survivor filter: niche min_views + recency window ONLY
        survivors: list[RawCandidateVideo] = []
        for candidate in deduped_pass1.values():
            if candidate.posted_at < since_utc:
                pass1_dropped_recency += 1
            if candidate.views < niche.min_views:
                pass1_dropped_views += 1
            if candidate.views >= niche.min_views and candidate.posted_at >= since_utc:
                survivors.append(candidate)
        # Deterministic ordering: highest-view survivors first so Pass-2 cap prioritizes strongest signals
        survivors.sort(key=lambda c: (-c.views, c.video_id))
        pass1_survivors_count = len(survivors)

        # Pass 2: enrich ONLY unique creators of Pass-1 survivors (with DB TTL cache + budget cap)
        creator_cache: dict[
            tuple[Platform, str],
            tuple[CreatorProfileSnapshot, BaselineResult, int],
        ] = {}
        capped_creators: set[tuple[Platform, str]] = set()
        failed_creators: set[tuple[Platform, str]] = set()

        for candidate in survivors:
            creator_key = (candidate.platform, candidate.creator_id)
            if creator_key in capped_creators or creator_key in failed_creators:
                continue

            if creator_key not in creator_cache:
                cached = (
                    repo.get_creator(candidate.platform, candidate.creator_id)
                    if cache_cutoff is not None
                    else None
                )
                if (
                    cached is not None
                    and cached.last_checked_at is not None
                    and cached.last_checked_at >= cache_cutoff
                    and cached.median_recent_views is not None
                ):
                    pass2_creators_cached_skipped += 1
                    profile = CreatorProfileSnapshot(
                        platform=cached.platform,
                        creator_id=cached.creator_id,
                        handle=cached.handle,
                        follower_count=cached.follower_count,
                        recent_views=(cached.median_recent_views,),
                        fetched_at=cached.last_checked_at,
                    )
                    baseline = BaselineResult(
                        median_recent_views=cached.median_recent_views,
                        sample_size=1,
                        excluded_outliers=0,
                        low_sample_baseline=cached.low_sample_baseline,
                    )
                    creator_cache[creator_key] = (profile, baseline, cached.id)
                else:
                    live_attempts = pass2_creators_fetched + pass2_creators_failed
                    if (
                        max_creators_pass2 is not None
                        and live_attempts >= max_creators_pass2
                    ):
                        capped_creators.add(creator_key)
                        pass2_creators_capped += 1
                        logger.info(
                            "Pass-2 cap (%d) reached; skipping live lookup for %s:%s",
                            max_creators_pass2,
                            candidate.platform.value,
                            candidate.creator_id,
                        )
                        continue

                    try:
                        profile = adapter.fetch_creator_baseline(
                            candidate.platform,
                            candidate.creator_id,
                            limit=baseline_limit,
                            creator_handle=candidate.creator_handle,
                        )
                    except ApifyAuthError:
                        raise
                    except Pass2BudgetExceededError:
                        capped_creators.add(creator_key)
                        pass2_creators_capped += 1
                        logger.info(
                            "Pass-2 adapter budget reached; skipping live lookup for %s:%s",
                            candidate.platform.value,
                            candidate.creator_id,
                        )
                        continue
                    except (RuntimeError, ValueError, LookupError) as exc:
                        failed_creators.add(creator_key)
                        pass2_creators_failed += 1
                        logger.warning(
                            "Pass-2 lookup failed for %s:%s (@%s): %s; skipping creator's candidates",
                            candidate.platform.value,
                            candidate.creator_id,
                            candidate.creator_handle,
                            exc,
                        )
                        continue

                    pass2_creators_fetched += 1
                    baseline = compute_creator_baseline(profile.recent_views)
                    creator_pk = repo.upsert_creator(profile, baseline)
                    creator_cache[creator_key] = (profile, baseline, creator_pk)

            profile, baseline, creator_pk = creator_cache[creator_key]
            items_enriched_pass2 += 1

            score = score_video(
                candidate,
                profile,
                niche,
                baseline=baseline,
                reference_time=ref_utc,
            )
            if score.status == VideoStatus.OUTLIER:
                outliers_flagged += 1
            elif score.status == VideoStatus.CANDIDATE:
                pass2_below_arbitrage_ratio += 1
            else:
                if "below_follower_min" in score.rejection_reasons:
                    pass2_rejected_follower_min += 1
                if "above_follower_max" in score.rejection_reasons:
                    pass2_rejected_follower_max += 1
                if score.is_ad_suspect:
                    pass2_ad_suspect += 1

            record = ScoredVideoRecord(
                platform=candidate.platform,
                video_id=candidate.video_id,
                creator_fk=creator_pk,
                niche_id=niche.id,
                watch_target_id=deduped_pass1_targets.get(
                    (candidate.platform, candidate.video_id)
                ),
                format_id=None,
                views=candidate.views,
                likes=candidate.likes,
                comments=candidate.comments,
                shares=candidate.shares if candidate.shares is not None else 0,
                posted_at=candidate.posted_at,
                raw_url=candidate.raw_url,
                media_url=candidate.media_url,
                subtitle_url=candidate.subtitle_url,
                arbitrage_ratio=score.arbitrage_ratio,
                niche_relative_ratio=score.niche_relative_ratio,
                is_ad_suspect=score.is_ad_suspect,
                execution_gap_score=None,
                transferability_score=None,
                recommended_play=None,
                status=score.status,
            )
            _, created = repo.upsert_video(record)
            if created:
                videos_inserted += 1
            else:
                videos_updated += 1

        repo.finish_scan_run(
            scan_run_id,
            status=ScanRunStatus.COMPLETED,
            items_scraped_pass1=items_scraped_pass1,
            items_enriched_pass2=items_enriched_pass2,
            outliers_flagged=outliers_flagged,
            finished_at=ref_utc,
        )
    except Exception:
        repo.finish_scan_run(
            scan_run_id,
            status=ScanRunStatus.FAILED,
            items_scraped_pass1=items_scraped_pass1,
            items_enriched_pass2=items_enriched_pass2,
            outliers_flagged=outliers_flagged,
            finished_at=ref_utc,
        )
        raise

    return ScanRunSummary(
        scan_run_id=scan_run_id,
        niche_id=niche.id,
        trigger_type=trigger_type,
        status=ScanRunStatus.COMPLETED,
        items_scraped_pass1=items_scraped_pass1,
        skipped_non_video=skipped_non_video,
        skipped_slideshows=skipped_slideshows,
        pass1_dropped_views=pass1_dropped_views,
        pass1_dropped_recency=pass1_dropped_recency,
        pass1_survivors=pass1_survivors_count,
        items_enriched_pass2=items_enriched_pass2,
        pass2_creators_fetched=pass2_creators_fetched,
        pass2_creators_cached_skipped=pass2_creators_cached_skipped,
        pass2_creators_capped=pass2_creators_capped,
        pass2_creators_failed=pass2_creators_failed,
        pass2_rejected_follower_min=pass2_rejected_follower_min,
        pass2_rejected_follower_max=pass2_rejected_follower_max,
        pass2_ad_suspect=pass2_ad_suspect,
        pass2_below_arbitrage_ratio=pass2_below_arbitrage_ratio,
        outliers_flagged=outliers_flagged,
        videos_inserted=videos_inserted,
        videos_updated=videos_updated,
        started_at=ref_utc,
        finished_at=ref_utc,
    )
