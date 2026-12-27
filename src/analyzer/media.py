"""Media extraction abstractions (transcript + key frames or video clip) and download bridge."""

from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from src.analyzer.schemas import (
    SILENT_AUDIO_TRANSCRIPT,
    ExtractedMedia,
    KeyFrame,
    VideoClip,
)
from src.models.domain import PersistedVideo, Platform

logger = logging.getLogger(__name__)

_VTT_TIMESTAMP_RE = re.compile(
    r"^\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}.*$"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class MediaExtractionError(RuntimeError):
    """Raised when key frames, video clip, or transcript cannot be extracted."""


class TranscriptProvider(Protocol):
    """Pluggable speech-to-text provider for local video/audio files."""

    def transcribe(self, video_path: Path, video: PersistedVideo) -> str:
        """Return spoken transcript text for `video_path`."""


class MediaExtractor(Protocol):
    """Extracts transcript + visual evidence (key frames or clip) for an outlier video."""

    def extract(self, video: PersistedVideo) -> ExtractedMedia:
        """Return validated `ExtractedMedia` for `video`."""


def parse_subtitle_text(raw_subtitle: str) -> str:
    """Strip WebVTT/SRT headers, cue indices, timestamps, and markup into clean spoken text."""
    lines: list[str] = []
    seen_recent: set[str] = set()
    for raw_line in raw_subtitle.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if (
            upper.startswith("WEBVTT")
            or upper.startswith("KIND:")
            or upper.startswith("LANGUAGE:")
            or line.isdigit()
            or _VTT_TIMESTAMP_RE.match(line)
        ):
            continue
        cleaned = _HTML_TAG_RE.sub("", line).strip()
        if cleaned and cleaned not in seen_recent:
            seen_recent.add(cleaned)
            lines.append(cleaned)
    return " ".join(lines).strip()


class StaticMediaExtractor:
    """Offline/fixture extractor returning pre-configured `ExtractedMedia` payloads."""

    def __init__(
        self,
        media_by_key: dict[tuple[Platform, str], ExtractedMedia] | None = None,
        *,
        default_factory: Callable[[PersistedVideo], ExtractedMedia] | None = None,
    ) -> None:
        self._media_by_key = dict(media_by_key or {})
        self._default_factory = default_factory
        self.calls: list[tuple[Platform, str]] = []

    def extract(self, video: PersistedVideo) -> ExtractedMedia:
        key = (video.platform, video.video_id)
        self.calls.append(key)
        if key in self._media_by_key:
            return self._media_by_key[key]
        if self._default_factory is not None:
            return self._default_factory(video)
        raise MediaExtractionError(
            f"No static media fixture configured for {video.platform.value}:{video.video_id}"
        )


def _default_media_locator(media_dir: Path) -> Callable[[PersistedVideo], Path]:
    def _locate(video: PersistedVideo) -> Path:
        return media_dir / f"{video.platform.value}_{video.video_id}.mp4"

    return _locate


def _read_sidecar_transcript(video_path: Path) -> str:
    for suffix in (".txt", ".srt", ".vtt"):
        candidate = video_path.with_suffix(suffix)
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8", errors="replace").strip()
            return parse_subtitle_text(raw) if suffix in (".srt", ".vtt") else raw
    # Also scan yt-dlp language-qualified subtitle sidecars (e.g. video.en.vtt)
    for pattern in (f"{video_path.stem}.*.vtt", f"{video_path.stem}.*.srt"):
        matches = sorted(video_path.parent.glob(pattern))
        if matches:
            raw = matches[0].read_text(encoding="utf-8", errors="replace").strip()
            return parse_subtitle_text(raw)
    return ""


def _extract_frames_with_ffmpeg(
    video_path: Path,
    *,
    frame_timestamps: tuple[float, ...],
    ffmpeg_binary: str,
    work_dir: Path,
    subprocess_runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> tuple[KeyFrame, ...]:
    if which_fn(ffmpeg_binary) is None:
        raise MediaExtractionError(
            f"ffmpeg binary {ffmpeg_binary!r} not found on PATH"
        )

    frames: list[KeyFrame] = []
    for idx, ts in enumerate(frame_timestamps):
        out_path = work_dir / f"frame_{idx:02d}.jpg"
        cmd = [
            ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "4",
            "-y",
            str(out_path),
        ]
        proc = subprocess_runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            encoded = base64.b64encode(out_path.read_bytes()).decode("ascii")
            frames.append(
                KeyFrame(
                    timestamp_seconds=ts,
                    mime_type="image/jpeg",
                    data_base64=encoded,
                )
            )

    if not frames:
        raise MediaExtractionError(
            f"ffmpeg produced zero readable key frames for {video_path}"
        )
    return tuple(frames)


class FFmpegMediaExtractor:
    """Extracts dense 0–3s + evenly spaced key frames (or clip) from local files via `ffmpeg`."""

    def __init__(
        self,
        media_dir: Path,
        *,
        mode: Literal["key_frames", "video_clip"] = "key_frames",
        frame_timestamps: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 6.0, 12.0),
        transcript_provider: TranscriptProvider | None = None,
        media_locator: Callable[[PersistedVideo], Path] | None = None,
        ffmpeg_binary: str = "ffmpeg",
        silent_fallback_transcript: str = SILENT_AUDIO_TRANSCRIPT,
    ) -> None:
        self._media_dir = media_dir
        self._mode = mode
        self._frame_timestamps = frame_timestamps
        self._transcript_provider = transcript_provider
        self._media_locator = media_locator or _default_media_locator(media_dir)
        self._ffmpeg_binary = ffmpeg_binary
        self._silent_fallback_transcript = silent_fallback_transcript

    def extract(self, video: PersistedVideo) -> ExtractedMedia:
        video_path = self._media_locator(video)
        if not video_path.is_file():
            raise MediaExtractionError(f"Video file not found for extraction: {video_path}")

        transcript = (
            self._transcript_provider.transcribe(video_path, video)
            if self._transcript_provider is not None
            else _read_sidecar_transcript(video_path)
        ).strip()
        if not transcript:
            transcript = self._silent_fallback_transcript

        if self._mode == "video_clip":
            clip_bytes = video_path.read_bytes()
            if not clip_bytes:
                raise MediaExtractionError(f"Video file is empty: {video_path}")
            clip = VideoClip(
                mime_type="video/mp4",
                data_base64=base64.b64encode(clip_bytes).decode("ascii"),
            )
            return ExtractedMedia(
                platform=video.platform,
                video_id=video.video_id,
                transcript=transcript,
                video_clip=clip,
                source_url=video.raw_url,
            )

        tmp_dir = tempfile.TemporaryDirectory(prefix="arbitrar_frames_")
        try:
            frames = _extract_frames_with_ffmpeg(
                video_path,
                frame_timestamps=self._frame_timestamps,
                ffmpeg_binary=self._ffmpeg_binary,
                work_dir=Path(tmp_dir.name),
            )
        finally:
            tmp_dir.cleanup()

        return ExtractedMedia(
            platform=video.platform,
            video_id=video.video_id,
            transcript=transcript,
            key_frames=frames,
            source_url=video.raw_url,
        )


class DownloadedMediaExtractor:
    """Downloads a remote video into an isolated temp dir, extracts frames/transcript, and cleans up.

    Download strategy:
    1. Direct HTTP GET on `video.media_url` when provided.
    2. Fallback to `yt-dlp` subprocess against `video.raw_url` (with subtitle capture).
    3. Silent/music-only videos resolve to `"[no spoken audio]"` instead of failing.
    4. Temp directory is unconditionally cleaned up in a `finally` block.
    """

    def __init__(
        self,
        *,
        mode: Literal["key_frames", "video_clip"] = "key_frames",
        frame_timestamps: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 6.0, 12.0),
        transcript_provider: TranscriptProvider | None = None,
        ffmpeg_binary: str = "ffmpeg",
        ytdlp_binary: str = "yt-dlp",
        download_timeout_seconds: float = 60.0,
        http_transport: httpx.BaseTransport | None = None,
        subprocess_runner: Callable[..., Any] = subprocess.run,
        which_fn: Callable[[str], str | None] = shutil.which,
        on_temp_dir_created: Callable[[Path], None] | None = None,
    ) -> None:
        self._mode = mode
        self._frame_timestamps = frame_timestamps
        self._transcript_provider = transcript_provider
        self._ffmpeg_binary = ffmpeg_binary
        self._ytdlp_binary = ytdlp_binary
        self._download_timeout_seconds = download_timeout_seconds
        self._http_transport = http_transport
        self._subprocess_runner = subprocess_runner
        self._which_fn = which_fn
        self._on_temp_dir_created = on_temp_dir_created

    def _download_direct(
        self,
        client: httpx.Client,
        media_url: str,
        dest_path: Path,
    ) -> bool:
        try:
            with client.stream("GET", media_url, follow_redirects=True) as response:
                if response.status_code < 200 or response.status_code >= 300:
                    logger.warning(
                        "Direct media download returned HTTP %d for %s; falling back to yt-dlp",
                        response.status_code,
                        media_url,
                    )
                    return False
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type.startswith("image/"):
                    logger.warning(
                        "Direct media URL %s returned non-video content-type %r; refusing to treat image as video",
                        media_url,
                        content_type,
                    )
                    return False
                written = 0
                with dest_path.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        if chunk:
                            handle.write(chunk)
                            written += len(chunk)
                return written > 0
        except httpx.HTTPError as exc:
            logger.warning(
                "Direct media download failed for %s (%s); falling back to yt-dlp",
                media_url,
                exc,
            )
            return False

    def _download_via_ytdlp(self, raw_url: str, tmp_root: Path) -> Path:
        if self._which_fn(self._ytdlp_binary) is None:
            raise MediaExtractionError(
                f"yt-dlp binary {self._ytdlp_binary!r} not found on PATH and direct media download unavailable"
            )

        output_template = str(tmp_root / "downloaded.%(ext)s")
        cmd = [
            self._ytdlp_binary,
            "--no-playlist",
            "--no-warnings",
            "--write-subs",
            "--write-auto-subs",
            "--sub-format",
            "vtt/srt/best",
            "-f",
            "mp4/best",
            "-o",
            output_template,
            raw_url,
        ]
        proc = self._subprocess_runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            stderr = getattr(proc, "stderr", "") or ""
            raise MediaExtractionError(
                f"yt-dlp failed (exit {proc.returncode}) for {raw_url}: {stderr[:300]}"
            )

        for ext in (".mp4", ".webm", ".mkv", ".mov"):
            candidates = sorted(tmp_root.glob(f"downloaded*{ext}"))
            for candidate in candidates:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate

        raise MediaExtractionError(f"yt-dlp completed but wrote no video file for {raw_url}")

    def _fetch_subtitle_url(
        self,
        client: httpx.Client,
        subtitle_url: str,
    ) -> str:
        try:
            response = client.get(subtitle_url, follow_redirects=True)
            if 200 <= response.status_code < 300 and response.text.strip():
                return parse_subtitle_text(response.text)
        except httpx.HTTPError as exc:
            logger.warning("Failed to download subtitle_url %s: %s", subtitle_url, exc)
        return ""

    def extract(self, video: PersistedVideo) -> ExtractedMedia:
        if video.platform == Platform.TIKTOK and "/photo/" in video.raw_url.lower():
            raise MediaExtractionError(
                f"Refusing to run FFmpeg/yt-dlp on TikTok photo slideshow URL: {video.raw_url}"
            )

        tmp_dir = tempfile.TemporaryDirectory(prefix="arbitrar_dl_")
        tmp_root = Path(tmp_dir.name)
        if self._on_temp_dir_created is not None:
            self._on_temp_dir_created(tmp_root)

        try:
            with httpx.Client(
                timeout=self._download_timeout_seconds,
                transport=self._http_transport,
            ) as client:
                direct_path = tmp_root / "downloaded.mp4"
                video_path: Path | None = None

                if video.media_url and self._download_direct(
                    client,
                    video.media_url,
                    direct_path,
                ):
                    video_path = direct_path

                if video_path is None:
                    video_path = self._download_via_ytdlp(video.raw_url, tmp_root)

                transcript = ""
                if video.subtitle_url:
                    transcript = self._fetch_subtitle_url(client, video.subtitle_url)
                if not transcript:
                    transcript = _read_sidecar_transcript(video_path)
                if not transcript and self._transcript_provider is not None:
                    transcript = self._transcript_provider.transcribe(video_path, video).strip()
                if not transcript:
                    transcript = SILENT_AUDIO_TRANSCRIPT

            if self._mode == "video_clip":
                clip_bytes = video_path.read_bytes()
                if not clip_bytes:
                    raise MediaExtractionError(f"Downloaded video file is empty: {video_path}")
                return ExtractedMedia(
                    platform=video.platform,
                    video_id=video.video_id,
                    transcript=transcript,
                    video_clip=VideoClip(
                        mime_type="video/mp4",
                        data_base64=base64.b64encode(clip_bytes).decode("ascii"),
                    ),
                    source_url=video.raw_url,
                )

            frames = _extract_frames_with_ffmpeg(
                video_path,
                frame_timestamps=self._frame_timestamps,
                ffmpeg_binary=self._ffmpeg_binary,
                work_dir=tmp_root,
                subprocess_runner=self._subprocess_runner,
                which_fn=self._which_fn,
            )
            return ExtractedMedia(
                platform=video.platform,
                video_id=video.video_id,
                transcript=transcript,
                key_frames=frames,
                source_url=video.raw_url,
            )
        finally:
            tmp_dir.cleanup()
