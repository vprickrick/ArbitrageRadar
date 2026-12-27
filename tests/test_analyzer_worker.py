"""End-to-end unit tests for the Phase 2 FormatAnalyzerWorker with mocked LLM responses."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path

import pytest

from src.analyzer.clustering import FormatClusterer
from src.analyzer.llm_client import LLMClientError
from src.analyzer.media import (
    FFmpegMediaExtractor,
    MediaExtractionError,
    StaticMediaExtractor,
)
from src.analyzer.schemas import (
    ExtractedMedia,
    FormatAnalysisRequest,
    FormatAnalysisResult,
    Hook0To3s,
    KeyFrame,
    MalformedLLMResponseError,
    parse_format_analysis_response,
)
from src.analyzer.worker import (
    FormatAnalyzerWorker,
    IneligibleVideoError,
    run_analysis_batch,
)
from src.db.repository import InMemoryRepository
from src.models.domain import (
    BarrierToEntry,
    MarketStage,
    NicheConfig,
    PersistedVideo,
    Platform,
    RecommendedPlay,
    ScoredVideoRecord,
    VideoStatus,
)


def _default_media(video: PersistedVideo) -> ExtractedMedia:
    return ExtractedMedia(
        platform=video.platform,
        video_id=video.video_id,
        transcript=f"Opening spoken hook for {video.video_id}. Here is the payoff.",
        key_frames=(
            KeyFrame(timestamp_seconds=0.0, data_base64="ZnJhbWUw"),
            KeyFrame(timestamp_seconds=2.5, data_base64="ZnJhbWUy"),
        ),
        source_url=video.raw_url,
    )


class _MockMultimodalLLM:
    """Deterministic mocked LLM returning scripted responses or raw JSON payloads per video_id."""

    def __init__(self, responses_by_video_id: dict[str, FormatAnalysisResult | str]) -> None:
        self._responses = responses_by_video_id
        self.received_requests: list[FormatAnalysisRequest] = []

    def analyze_format(self, request: FormatAnalysisRequest) -> FormatAnalysisResult:
        self.received_requests.append(request)
        raw = self._responses[request.video.video_id]
        if isinstance(raw, FormatAnalysisResult):
            return raw
        return parse_format_analysis_response(raw)


def _insert_video(
    repo: InMemoryRepository,
    *,
    video_id: str,
    creator_fk: int,
    niche_id: int,
    views: int,
    posted_at: datetime,
    status: VideoStatus = VideoStatus.OUTLIER,
    is_ad_suspect: bool = False,
) -> int:
    pk, _ = repo.upsert_video(
        ScoredVideoRecord(
            platform=Platform.TIKTOK,
            video_id=video_id,
            creator_fk=creator_fk,
            niche_id=niche_id,
            views=views,
            likes=int(views * 0.08),
            comments=int(views * 0.005),
            shares=int(views * 0.004),
            posted_at=posted_at,
            raw_url=f"https://www.tiktok.com/@creator{creator_fk}/video/{video_id}",
            arbitrage_ratio=15.0,
            niche_relative_ratio=8.0,
            is_ad_suspect=is_ad_suspect,
            status=status,
        )
    )
    return pk


def _analysis_result(
    *,
    archetype: str = "price-tier comparison challenge",
    recommended_play: RecommendedPlay = RecommendedPlay.PLAY1_OUTEXECUTE,
    barrier: BarrierToEntry = BarrierToEntry.LOW,
    execution_gap: int = 8,
    transferability: int = 7,
    is_one_off_luck: bool = False,
) -> FormatAnalysisResult:
    return FormatAnalysisResult(
        hook_0_3s=Hook0To3s(
            visual_pattern_interrupt="Sudden split-screen holding cheap vs expensive tool",
            on_screen_text="$10 vs $500 Setup",
            opening_spoken_line="Stop overpaying before you see this comparison.",
        ),
        format_archetype=archetype,
        retention_mechanism="Blind test reveal deferred until final 2 seconds",
        execution_gap_score=execution_gap,
        barrier_to_entry=barrier,
        transferability_score=transferability,
        recommended_play=recommended_play,
        recommended_play_rationale=(
            "High views on rough handheld footage reveal strong unsatisfied audience demand. "
            "Executing with crisp lighting and tighter pacing can capture this traffic."
        ),
        is_one_off_luck=is_one_off_luck,
    )


def test_worker_strictly_skips_ineligible_and_ad_suspect_videos(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    _insert_video(
        repo,
        video_id="eligible-1",
        creator_fk=1,
        niche_id=target_niche.id,
        views=120_000,
        posted_at=reference_time - timedelta(hours=3),
        status=VideoStatus.OUTLIER,
        is_ad_suspect=False,
    )
    _insert_video(
        repo,
        video_id="ad-outlier-2",
        creator_fk=2,
        niche_id=target_niche.id,
        views=250_000,
        posted_at=reference_time - timedelta(hours=2),
        status=VideoStatus.OUTLIER,
        is_ad_suspect=True,
    )
    _insert_video(
        repo,
        video_id="candidate-3",
        creator_fk=3,
        niche_id=target_niche.id,
        views=60_000,
        posted_at=reference_time - timedelta(hours=1),
        status=VideoStatus.CANDIDATE,
        is_ad_suspect=False,
    )
    _insert_video(
        repo,
        video_id="already-analyzed-4",
        creator_fk=4,
        niche_id=target_niche.id,
        views=140_000,
        posted_at=reference_time - timedelta(hours=4),
        status=VideoStatus.ANALYZED,
        is_ad_suspect=False,
    )

    extractor = StaticMediaExtractor(default_factory=_default_media)
    llm = _MockMultimodalLLM({"eligible-1": _analysis_result()})

    summary = run_analysis_batch(
        repo,
        media_extractor=extractor,
        llm_client=llm,
        reference_time=reference_time,
    )

    assert summary.eligible_count == 1
    assert summary.analyzed_count == 1
    assert extractor.calls == [(Platform.TIKTOK, "eligible-1")]
    assert [req.video.video_id for req in llm.received_requests] == ["eligible-1"]

    # Direct invocation on an ad-suspect video must fail loudly
    worker = FormatAnalyzerWorker(media_extractor=extractor, llm_client=llm)
    ad_video = repo._entry_to_persisted_video(repo.videos[(Platform.TIKTOK, "ad-outlier-2")])
    with pytest.raises(IneligibleVideoError):
        worker.analyze_video(ad_video, repo, reference_time=reference_time)


def test_worker_downgrades_one_off_luck_to_noise_without_creating_format_or_snapshot(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    _insert_video(
        repo,
        video_id="celebrity-cameo-1",
        creator_fk=1,
        niche_id=target_niche.id,
        views=2_500_000,
        posted_at=reference_time - timedelta(hours=5),
    )

    extractor = StaticMediaExtractor(default_factory=_default_media)
    llm = _MockMultimodalLLM(
        {
            "celebrity-cameo-1": _analysis_result(
                archetype="unplanned celebrity photobomb",
                is_one_off_luck=True,
            )
        }
    )

    summary = run_analysis_batch(
        repo,
        media_extractor=extractor,
        llm_client=llm,
        reference_time=reference_time,
    )

    assert summary.eligible_count == 1
    assert summary.analyzed_count == 0
    assert summary.downgraded_luck_count == 1
    assert summary.formats_created == 0
    assert summary.snapshots_updated == 0
    assert len(repo.list_formats()) == 0
    assert len(repo.format_snapshots) == 0

    entry = repo.videos[(Platform.TIKTOK, "celebrity-cameo-1")]
    assert entry["record"].status == VideoStatus.NOISE
    assert entry["record"].format_id is None
    assert entry["record"].recommended_play is None
    assert entry["is_one_off_luck"] is True
    assert entry["analysis_payload"]["is_one_off_luck"] is True


def test_worker_clusters_repeat_breakouts_and_transitions_market_stage(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    # Two distinct small creators break out with the same underlying format
    _insert_video(
        repo,
        video_id="breakout-a",
        creator_fk=10,
        niche_id=target_niche.id,
        views=140_000,
        posted_at=reference_time - timedelta(hours=10),
    )
    _insert_video(
        repo,
        video_id="breakout-b",
        creator_fk=20,
        niche_id=target_niche.id,
        views=180_000,
        posted_at=reference_time - timedelta(hours=4),
    )

    extractor = StaticMediaExtractor(default_factory=_default_media)
    llm = _MockMultimodalLLM(
        {
            "breakout-a": _analysis_result(archetype="Price-Tier Comparison Challenge"),
            "breakout-b": _analysis_result(archetype="price tier comparison challenges"),
        }
    )

    summary = run_analysis_batch(
        repo,
        media_extractor=extractor,
        llm_client=llm,
        clusterer=FormatClusterer(),
        reference_time=reference_time,
    )

    assert summary.eligible_count == 2
    assert summary.analyzed_count == 2
    assert summary.formats_created == 1
    assert summary.formats_matched == 1
    assert summary.snapshots_updated == 1

    formats = repo.list_formats()
    assert len(formats) == 1
    fmt = formats[0]
    assert fmt.slug == "price-tier-comparison-challenge"
    # 2 distinct creators with median 160k >= 50k min_views -> EARLY_ARBITRAGE
    assert fmt.market_stage == MarketStage.EARLY_ARBITRAGE

    rec_a = repo.videos[(Platform.TIKTOK, "breakout-a")]["record"]
    rec_b = repo.videos[(Platform.TIKTOK, "breakout-b")]["record"]
    assert rec_a.format_id == fmt.id
    assert rec_b.format_id == fmt.id
    assert rec_a.status == VideoStatus.ANALYZED
    assert rec_b.status == VideoStatus.ANALYZED
    assert rec_a.execution_gap_score == 8
    assert rec_a.recommended_play == RecommendedPlay.PLAY1_OUTEXECUTE

    snap = summary.updated_snapshots[0]
    assert snap.unique_creators_7d == 2
    assert snap.outlier_videos_7d == 2
    assert snap.median_views_7d == 160_000
    assert snap.market_stage == MarketStage.EARLY_ARBITRAGE


def test_donor_niche_video_receives_active_target_niches_for_play2_port(
    target_niche: NicheConfig,
    donor_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    repo.add_niche(donor_niche)

    _insert_video(
        repo,
        video_id="donor-vid-1",
        creator_fk=99,
        niche_id=donor_niche.id,
        views=600_000,
        posted_at=reference_time - timedelta(hours=3),
    )

    extractor = StaticMediaExtractor(default_factory=_default_media)
    llm = _MockMultimodalLLM(
        {
            "donor-vid-1": _analysis_result(
                archetype="3-question street trivia",
                recommended_play=RecommendedPlay.PLAY2_PORT,
                transferability=9,
                execution_gap=6,
            )
        }
    )

    summary = run_analysis_batch(
        repo,
        media_extractor=extractor,
        llm_client=llm,
        reference_time=reference_time,
    )

    assert summary.analyzed_count == 1
    assert len(llm.received_requests) == 1
    req = llm.received_requests[0]
    assert req.niche.id == donor_niche.id
    assert [n.slug for n in req.active_target_niches] == [target_niche.slug]

    rec = repo.videos[(Platform.TIKTOK, "donor-vid-1")]["record"]
    assert rec.recommended_play == RecommendedPlay.PLAY2_PORT
    assert rec.transferability_score == 9


def test_malformed_llm_response_fails_loudly_without_corrupting_video(
    target_niche: NicheConfig,
    reference_time: datetime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    _insert_video(
        repo,
        video_id="bad-json-1",
        creator_fk=1,
        niche_id=target_niche.id,
        views=100_000,
        posted_at=reference_time - timedelta(hours=1),
    )

    extractor = StaticMediaExtractor(default_factory=_default_media)
    llm = _MockMultimodalLLM({"bad-json-1": '{"execution_gap_score": 999}'})

    # Direct single-video analysis still raises MalformedLLMResponseError loudly
    worker = FormatAnalyzerWorker(media_extractor=extractor, llm_client=llm)
    bad_video = repo._entry_to_persisted_video(repo.videos[(Platform.TIKTOK, "bad-json-1")])
    with pytest.raises(MalformedLLMResponseError):
        worker.analyze_video(bad_video, repo, reference_time=reference_time)

    # Batch run isolates the malformed response, logs a warning, increments failed_count,
    # and leaves the video untouched as an unanalyzed outlier for future retry.
    with caplog.at_level(logging.WARNING):
        summary = run_analysis_batch(
            repo,
            media_extractor=extractor,
            llm_client=llm,
            reference_time=reference_time,
        )

    assert summary.eligible_count == 1
    assert summary.analyzed_count == 0
    assert summary.failed_count == 1
    assert "MalformedLLMResponseError" in caplog.text

    rec = repo.videos[(Platform.TIKTOK, "bad-json-1")]["record"]
    assert rec.status == VideoStatus.OUTLIER
    assert rec.format_id is None
    assert len(repo.list_formats()) == 0


def test_worker_run_batch_isolates_llm_media_and_malformed_failures_and_continues(
    target_niche: NicheConfig,
    reference_time: datetime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)

    for idx, vid in enumerate(["llm-503", "media-fail", "bad-json", "good-video"], start=1):
        _insert_video(
            repo,
            video_id=vid,
            creator_fk=idx,
            niche_id=target_niche.id,
            views=120_000 + idx * 10_000,
            posted_at=reference_time - timedelta(hours=idx),
        )

    class _SelectiveMediaExtractor:
        def extract(self, video: PersistedVideo) -> ExtractedMedia:
            if video.video_id == "media-fail":
                raise MediaExtractionError("yt-dlp download failed")
            return _default_media(video)

    class _SelectiveLLM:
        def analyze_format(self, request: FormatAnalysisRequest) -> FormatAnalysisResult:
            vid = request.video.video_id
            if vid == "llm-503":
                raise LLMClientError("HTTP 503 high demand", status_code=503)
            if vid == "bad-json":
                return parse_format_analysis_response("{not json")
            return _analysis_result(archetype="POV dating breakdown")

    with caplog.at_level(logging.WARNING):
        summary = run_analysis_batch(
            repo,
            media_extractor=_SelectiveMediaExtractor(),
            llm_client=_SelectiveLLM(),
            reference_time=reference_time,
        )

    assert summary.eligible_count == 4
    assert summary.analyzed_count == 1
    assert summary.failed_count == 3
    assert summary.formats_created == 1
    assert summary.snapshots_updated == 1

    # Failed videos stay untouched as unanalyzed OUTLIER rows for the next run
    for failed_vid in ("llm-503", "media-fail", "bad-json"):
        entry = repo.videos[(Platform.TIKTOK, failed_vid)]
        assert entry["record"].status == VideoStatus.OUTLIER
        assert entry["record"].format_id is None
        assert entry["analyzed_at"] is None

    # Good video was analyzed, linked to a format, and ready for Telegram digest
    good_entry = repo.videos[(Platform.TIKTOK, "good-video")]
    assert good_entry["record"].status == VideoStatus.ANALYZED
    assert good_entry["record"].format_id is not None
    assert "LLMClientError" in caplog.text
    assert "MediaExtractionError" in caplog.text
    assert "MalformedLLMResponseError" in caplog.text


def test_ffmpeg_media_extractor_clip_mode_and_missing_file_error(
    tmp_path: Path,
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video_file = tmp_path / "tiktok_clip-1.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (tmp_path / "tiktok_clip-1.txt").write_text("Spoken line from sidecar.", encoding="utf-8")

    video = PersistedVideo(
        id=1,
        platform=Platform.TIKTOK,
        video_id="clip-1",
        creator_fk=1,
        niche_id=target_niche.id,
        views=100_000,
        likes=5_000,
        comments=400,
        shares=200,
        posted_at=reference_time,
        raw_url="https://www.tiktok.com/@u/video/clip-1",
        status=VideoStatus.OUTLIER,
    )

    extractor = FFmpegMediaExtractor(tmp_path, mode="video_clip")
    extracted = extractor.extract(video)
    assert extracted.video_clip is not None
    assert extracted.transcript == "Spoken line from sidecar."

    missing_video = video.model_copy(update={"video_id": "missing-999"})
    with pytest.raises(MediaExtractionError):
        extractor.extract(missing_video)
