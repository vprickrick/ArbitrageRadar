"""Phase 2 Multimodal Format Deconstructor & Clustering Worker."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from src.analyzer.clustering import FormatClusterer
from src.analyzer.llm_client import LLMClientError, MultimodalLLMClient
from src.analyzer.media import MediaExtractionError, MediaExtractor
from src.analyzer.schemas import (
    AnalysisBatchSummary,
    FormatAnalysisRequest,
    MalformedLLMResponseError,
    VideoAnalysisOutcome,
)
from src.analyzer.snapshots import recompute_format_snapshots
from src.db.repository import Repository
from src.models.domain import (
    PersistedVideo,
    VideoAnalysisUpdate,
    VideoStatus,
)

logger = logging.getLogger(__name__)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class IneligibleVideoError(ValueError):
    """Raised if a caller attempts to analyze a video violating Phase 2 eligibility rules."""


class FormatAnalyzerWorker:
    """Orchestrates media extraction, multimodal LLM deconstruction, clustering, and snapshots.

    Invariant #1 enforcement:
    - Processes ONLY videos with `status == 'outlier'` AND `is_ad_suspect == False`.
    - Downgrades `is_one_off_luck == True` videos to `status = 'noise'` without creating
      a format or polluting `format_snapshots`.
    - Clusters repeatable formats onto existing `formats` rows and recomputes
      `format_snapshots` + `formats.market_stage` via `classify_market_stage()` after each batch.
    """

    def __init__(
        self,
        *,
        media_extractor: MediaExtractor,
        llm_client: MultimodalLLMClient,
        clusterer: FormatClusterer | None = None,
    ) -> None:
        self._media_extractor = media_extractor
        self._llm_client = llm_client
        self._clusterer = clusterer or FormatClusterer()

    def analyze_video(
        self,
        video: PersistedVideo,
        repo: Repository,
        *,
        reference_time: datetime,
    ) -> VideoAnalysisOutcome:
        """Analyze one strictly eligible outlier video and persist its outcome."""
        if video.status != VideoStatus.OUTLIER or video.is_ad_suspect:
            raise IneligibleVideoError(
                f"Video {video.platform.value}:{video.video_id} is ineligible for analysis "
                f"(status={video.status.value!r}, is_ad_suspect={video.is_ad_suspect})"
            )

        ref_utc = _ensure_utc(reference_time)
        niche = repo.get_niche(video.niche_id)
        active_targets = tuple(repo.list_active_target_niches())

        extracted_media = self._media_extractor.extract(video)
        request = FormatAnalysisRequest(
            video=video,
            niche=niche,
            active_target_niches=active_targets,
            media=extracted_media,
        )
        analysis = self._llm_client.analyze_format(request)
        payload_dict = analysis.model_dump(mode="json")

        # Luck-filtering: downgrade unrepeatable one-offs to noise without creating formats
        if analysis.is_one_off_luck:
            repo.save_video_analysis(
                video.id,
                VideoAnalysisUpdate(
                    format_id=None,
                    execution_gap_score=analysis.execution_gap_score,
                    transferability_score=analysis.transferability_score,
                    recommended_play=None,
                    status=VideoStatus.NOISE,
                    is_one_off_luck=True,
                    analysis_payload=payload_dict,
                    analyzed_at=ref_utc,
                ),
            )
            return VideoAnalysisOutcome(
                video_pk=video.id,
                platform=video.platform,
                video_id=video.video_id,
                niche_id=video.niche_id,
                status=VideoStatus.NOISE,
                format_id=None,
                format_created=False,
                downgraded_as_luck=True,
                analysis=analysis,
            )

        cluster_match = self._clusterer.match_or_create(
            analysis,
            repo,
            seen_at=max(ref_utc, video.posted_at),
        )
        format_id = cluster_match.format_record.id

        repo.save_video_analysis(
            video.id,
            VideoAnalysisUpdate(
                format_id=format_id,
                execution_gap_score=analysis.execution_gap_score,
                transferability_score=analysis.transferability_score,
                recommended_play=analysis.recommended_play,
                status=VideoStatus.ANALYZED,
                is_one_off_luck=False,
                analysis_payload=payload_dict,
                analyzed_at=ref_utc,
            ),
        )

        return VideoAnalysisOutcome(
            video_pk=video.id,
            platform=video.platform,
            video_id=video.video_id,
            niche_id=video.niche_id,
            status=VideoStatus.ANALYZED,
            format_id=format_id,
            format_created=cluster_match.created,
            downgraded_as_luck=False,
            analysis=analysis,
        )

    def run_batch(
        self,
        repo: Repository,
        *,
        reference_time: datetime,
        niche_id: int | None = None,
        limit: int = 50,
    ) -> AnalysisBatchSummary:
        """Fetch eligible outliers, analyze and cluster them, then update affected snapshots."""
        ref_utc = _ensure_utc(reference_time)
        eligible = repo.list_eligible_outliers(niche_id=niche_id, limit=limit)

        outcomes: list[VideoAnalysisOutcome] = []
        affected_pairs: set[tuple[int, int]] = set()
        analyzed_count = 0
        downgraded_luck_count = 0
        failed_count = 0
        formats_created = 0
        formats_matched = 0

        for video in eligible:
            try:
                outcome = self.analyze_video(video, repo, reference_time=ref_utc)
            except (LLMClientError, MediaExtractionError, MalformedLLMResponseError) as exc:
                failed_count += 1
                logger.warning(
                    "Analysis failed for %s:%s (video_pk=%d, %s): %s; leaving unanalyzed for retry",
                    video.platform.value,
                    video.video_id,
                    video.id,
                    type(exc).__name__,
                    exc,
                )
                continue
            outcomes.append(outcome)
            if outcome.downgraded_as_luck:
                downgraded_luck_count += 1
            else:
                analyzed_count += 1
                if outcome.format_created:
                    formats_created += 1
                else:
                    formats_matched += 1
                if outcome.format_id is not None:
                    affected_pairs.add((outcome.format_id, outcome.niche_id))

        updated_snapshots = (
            recompute_format_snapshots(
                affected_pairs,
                repo,
                reference_time=ref_utc,
            )
            if affected_pairs
            else []
        )

        return AnalysisBatchSummary(
            eligible_count=len(eligible),
            analyzed_count=analyzed_count,
            downgraded_luck_count=downgraded_luck_count,
            failed_count=failed_count,
            formats_created=formats_created,
            formats_matched=formats_matched,
            snapshots_updated=len(updated_snapshots),
            outcomes=tuple(outcomes),
            updated_snapshots=tuple(updated_snapshots),
        )


def run_analysis_batch(
    repo: Repository,
    *,
    media_extractor: MediaExtractor,
    llm_client: MultimodalLLMClient,
    reference_time: datetime,
    clusterer: FormatClusterer | None = None,
    niche_id: int | None = None,
    limit: int = 50,
) -> AnalysisBatchSummary:
    """Convenience entrypoint running a single Phase 2 multimodal analysis batch."""
    worker = FormatAnalyzerWorker(
        media_extractor=media_extractor,
        llm_client=llm_client,
        clusterer=clusterer,
    )
    return worker.run_batch(
        repo,
        reference_time=reference_time,
        niche_id=niche_id,
        limit=limit,
    )
