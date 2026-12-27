"""Strict Pydantic v2 schemas for Phase 2 multimodal format analysis."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from src.models.domain import (
    BarrierToEntry,
    FormatRecord,
    FormatSnapshotRecord,
    NicheConfig,
    PersistedVideo,
    Platform,
    RecommendedPlay,
    StrictDomainModel,
    VideoStatus,
)

_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:e\.g|i\.e|vs|etc|mr|mrs|ms|dr|prof|jr|sr|u\.s|u\.k|no)\.",
    flags=re.IGNORECASE,
)
_DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+(?:\s+|$)")
_MARKDOWN_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\r?\n?(.*?)\r?\n?\s*```\s*$",
    flags=re.DOTALL,
)

ALLOWED_ANALYSIS_BARRIERS = frozenset(
    {
        BarrierToEntry.LOW,
        BarrierToEntry.MEDIUM,
        BarrierToEntry.HIGH,
    }
)


class MalformedLLMResponseError(ValueError):
    """Raised when an LLM response is invalid JSON or violates `FormatAnalysisResult`."""


def count_sentences(text: str) -> int:
    """Count sentences while preserving decimals (1.5M) and common abbreviations (e.g.)."""
    cleaned = _ABBREVIATION_PATTERN.sub("ABBR", text.strip())
    cleaned = _DECIMAL_PATTERN.sub("DEC", cleaned)
    parts = [part.strip() for part in _SENTENCE_SPLIT_PATTERN.split(cleaned) if part.strip()]
    return len(parts)


class Hook0To3s(StrictDomainModel):
    """Structured breakdown of the opening 0–3 seconds of a video."""

    visual_pattern_interrupt: str = Field(min_length=1)
    on_screen_text: str = Field(default="")
    opening_spoken_line: str = Field(default="")

    @field_validator("visual_pattern_interrupt")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("visual_pattern_interrupt must not be blank")
        return stripped

    @field_validator("on_screen_text", "opening_spoken_line")
    @classmethod
    def _strip_optional(cls, value: str) -> str:
        return value.strip()

    def to_hook_pattern(self) -> str:
        """Build a concise single-line hook summary stored in `formats.hook_pattern`."""
        parts = [f"Visual: {self.visual_pattern_interrupt}"]
        if self.on_screen_text:
            parts.append(f"Text: {self.on_screen_text}")
        if self.opening_spoken_line:
            parts.append(f"Spoken: {self.opening_spoken_line}")
        return " | ".join(parts)


class FormatAnalysisResult(StrictDomainModel):
    """Strict validated JSON output contract for the Multimodal Format Deconstructor."""

    hook_0_3s: Hook0To3s
    format_archetype: str = Field(min_length=2)
    retention_mechanism: str = Field(min_length=3)
    execution_gap_score: int = Field(ge=1, le=10)
    barrier_to_entry: BarrierToEntry
    transferability_score: int = Field(ge=1, le=10)
    recommended_play: RecommendedPlay
    recommended_play_rationale: str = Field(min_length=10)
    is_one_off_luck: bool

    @field_validator("format_archetype", "retention_mechanism")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("Field must contain meaningful non-whitespace text")
        return stripped

    @field_validator("barrier_to_entry")
    @classmethod
    def _validate_known_barrier(cls, value: BarrierToEntry) -> BarrierToEntry:
        if value not in ALLOWED_ANALYSIS_BARRIERS:
            raise ValueError(
                "barrier_to_entry must be one of 'low', 'medium', or 'high'"
            )
        return value

    @field_validator("recommended_play_rationale")
    @classmethod
    def _validate_two_sentence_rationale(cls, value: str) -> str:
        stripped = value.strip()
        sentence_total = count_sentences(stripped)
        if sentence_total != 2:
            raise ValueError(
                f"recommended_play_rationale must be exactly 2 sentences, got {sentence_total}"
            )
        return stripped


def _strip_markdown_code_fences(raw_text: str) -> str:
    """Strip outer markdown code fences (e.g. ```json ... ```) when present."""
    stripped = raw_text.strip()
    match = _MARKDOWN_CODE_FENCE_PATTERN.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_format_analysis_response(
    raw_payload: str | dict[str, Any],
) -> FormatAnalysisResult:
    """Parse and strictly validate raw LLM JSON text or dict into `FormatAnalysisResult`.

    Strips accidental outer markdown code fences (e.g. ```` ```json ... ``` ````) before
    parsing. Fails loudly with `MalformedLLMResponseError` on syntax errors, extra fields,
    missing required keys, or out-of-range scores.
    """
    try:
        if isinstance(raw_payload, str):
            data = json.loads(_strip_markdown_code_fences(raw_payload))
        elif isinstance(raw_payload, dict):
            data = raw_payload
        else:
            raise MalformedLLMResponseError(
                f"Unsupported LLM payload type: {type(raw_payload).__name__}"
            )
        if not isinstance(data, dict):
            raise MalformedLLMResponseError(
                f"LLM JSON root must be an object, got {type(data).__name__}"
            )
        return FormatAnalysisResult.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise MalformedLLMResponseError(
            f"Invalid FormatAnalysisResult payload: {exc}"
        ) from exc


class KeyFrame(StrictDomainModel):
    """Single extracted video frame encoded as base64 image data."""

    timestamp_seconds: float = Field(ge=0.0)
    mime_type: Literal["image/jpeg", "image/png", "image/webp"] = "image/jpeg"
    data_base64: str = Field(min_length=1)


class VideoClip(StrictDomainModel):
    """Short video clip payload encoded as base64."""

    mime_type: Literal["video/mp4", "video/webm", "video/quicktime"] = "video/mp4"
    data_base64: str = Field(min_length=1)
    duration_seconds: float | None = Field(default=None, gt=0.0)


SILENT_AUDIO_TRANSCRIPT = "[no spoken audio]"


class ExtractedMedia(StrictDomainModel):
    """Multimodal evidence extracted from an outlier video: transcript + frames or clip.

    Silent or music-only videos (empty or `"[no spoken audio]"` transcript) are explicitly
    allowed as long as visual evidence (`key_frames` or `video_clip`) is present.
    """

    platform: Platform
    video_id: str = Field(min_length=1)
    transcript: str = Field(default="")
    key_frames: tuple[KeyFrame, ...] = ()
    video_clip: VideoClip | None = None
    caption: str = Field(default="")
    source_url: str = Field(default="")

    @field_validator("transcript")
    @classmethod
    def _strip_transcript(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def _require_visual_evidence(self) -> ExtractedMedia:
        if not self.key_frames and self.video_clip is None:
            raise ValueError(
                "ExtractedMedia must include at least one key_frame or a video_clip"
            )
        return self


class FormatAnalysisRequest(StrictDomainModel):
    """Complete input bundle passed to a `MultimodalLLMClient`."""

    video: PersistedVideo
    niche: NicheConfig
    active_target_niches: tuple[NicheConfig, ...] = ()
    media: ExtractedMedia


class FormatClusterMatch(StrictDomainModel):
    """Outcome of matching or creating a format row in `formats`."""

    format_record: FormatRecord
    created: bool
    similarity_score: float = Field(ge=0.0, le=1.0)
    match_strategy: Literal[
        "exact_slug",
        "embedding",
        "taxonomy_lexical",
        "created_new",
    ]


class VideoAnalysisOutcome(StrictDomainModel):
    """Per-video outcome returned by `FormatAnalyzerWorker`."""

    video_pk: int = Field(ge=1)
    platform: Platform
    video_id: str = Field(min_length=1)
    niche_id: int = Field(ge=1)
    status: VideoStatus
    format_id: int | None = Field(default=None, ge=1)
    format_created: bool = False
    downgraded_as_luck: bool = False
    analysis: FormatAnalysisResult


class AnalysisBatchSummary(StrictDomainModel):
    """Aggregate report returned after analyzing a batch of eligible outlier videos."""

    eligible_count: int = Field(ge=0)
    analyzed_count: int = Field(ge=0)
    downgraded_luck_count: int = Field(ge=0)
    failed_count: int = Field(default=0, ge=0)
    formats_created: int = Field(ge=0)
    formats_matched: int = Field(ge=0)
    snapshots_updated: int = Field(ge=0)
    outcomes: tuple[VideoAnalysisOutcome, ...] = ()
    updated_snapshots: tuple[FormatSnapshotRecord, ...] = ()
