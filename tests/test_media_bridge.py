"""Unit tests for Media Download Bridge, silent-video support, and temp cleanup."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.analyzer.media import (
    DownloadedMediaExtractor,
    MediaExtractionError,
    parse_subtitle_text,
)
from src.analyzer.schemas import (
    SILENT_AUDIO_TRANSCRIPT,
    ExtractedMedia,
    KeyFrame,
)
from src.models.domain import PersistedVideo, Platform, VideoStatus


def _make_persisted_video(
    reference_time: datetime,
    *,
    video_id: str = "vid-dl-1",
    media_url: str | None = "https://cdn.example.com/video.mp4",
    subtitle_url: str | None = None,
) -> PersistedVideo:
    return PersistedVideo(
        id=1,
        platform=Platform.TIKTOK,
        video_id=video_id,
        creator_fk=1,
        niche_id=1,
        views=120_000,
        likes=8_000,
        comments=400,
        shares=250,
        posted_at=reference_time,
        raw_url=f"https://www.tiktok.com/@creator/video/{video_id}",
        media_url=media_url,
        subtitle_url=subtitle_url,
        status=VideoStatus.OUTLIER,
    )


def test_extracted_media_allows_silent_and_music_only_transcripts() -> None:
    empty_transcript = ExtractedMedia(
        platform=Platform.TIKTOK,
        video_id="silent-1",
        transcript="",
        key_frames=(KeyFrame(timestamp_seconds=0.0, data_base64="ZmFrZQ=="),),
    )
    assert empty_transcript.transcript == ""

    sentinel_transcript = ExtractedMedia(
        platform=Platform.TIKTOK,
        video_id="silent-2",
        transcript=SILENT_AUDIO_TRANSCRIPT,
        key_frames=(KeyFrame(timestamp_seconds=1.0, data_base64="ZmFrZQ=="),),
    )
    assert sentinel_transcript.transcript == "[no spoken audio]"


def test_parse_subtitle_text_strips_vtt_and_srt_metadata() -> None:
    raw_vtt = """WEBVTT
Kind: captions
Language: en

1
00:00:00.000 --> 00:00:02.000
<b>Wait until you see this!</b>

2
00:00:02.000 --> 00:00:04.500
This five dollar tool beats the pro model.
"""
    assert parse_subtitle_text(raw_vtt) == (
        "Wait until you see this! This five dollar tool beats the pro model."
    )


def test_downloaded_media_extractor_direct_url_subtitles_and_temp_cleanup(
    reference_time: datetime,
) -> None:
    created_temp_dirs: list[Path] = []
    ffmpeg_commands: list[list[str]] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".mp4"):
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42fakebytes")
        if str(request.url).endswith(".vtt"):
            return httpx.Response(
                200,
                text="WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nDirect subtitle hook line.\n",
            )
        return httpx.Response(404)

    def fake_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        ffmpeg_commands.append(cmd)
        # Write fake JPEG output file at last argument path
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    extractor = DownloadedMediaExtractor(
        frame_timestamps=(0.0, 2.0),
        http_transport=httpx.MockTransport(http_handler),
        subprocess_runner=fake_subprocess,
        which_fn=lambda binary: f"/usr/bin/{binary}",
        on_temp_dir_created=created_temp_dirs.append,
    )

    video = _make_persisted_video(
        reference_time,
        media_url="https://cdn.example.com/direct.mp4",
        subtitle_url="https://cdn.example.com/direct.vtt",
    )
    media = extractor.extract(video)

    assert len(media.key_frames) == 2
    assert media.transcript == "Direct subtitle hook line."
    assert len(ffmpeg_commands) == 2
    assert len(created_temp_dirs) == 1
    # Temp directory must be completely cleaned up in finally
    assert not created_temp_dirs[0].exists()


def test_downloaded_media_extractor_falls_back_to_ytdlp_and_handles_silent_video(
    reference_time: datetime,
) -> None:
    created_temp_dirs: list[Path] = []
    invoked_binaries: list[str] = []

    def http_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="expired direct url")

    def fake_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        invoked_binaries.append(cmd[0])
        if cmd[0] == "yt-dlp":
            out_template = cmd[cmd.index("-o") + 1]
            dest = Path(out_template.replace("%(ext)s", "mp4"))
            dest.write_bytes(b"\x00\x00\x00\x18ftypmp42ytdlp")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0framebytes")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected binary: {cmd[0]}")

    extractor = DownloadedMediaExtractor(
        frame_timestamps=(0.0, 1.5),
        http_transport=httpx.MockTransport(http_handler),
        subprocess_runner=fake_subprocess,
        which_fn=lambda binary: f"/usr/bin/{binary}",
        on_temp_dir_created=created_temp_dirs.append,
    )

    video = _make_persisted_video(
        reference_time,
        video_id="silent-ytdlp-1",
        media_url="https://cdn.example.com/expired.mp4",
        subtitle_url=None,
    )
    media = extractor.extract(video)

    assert invoked_binaries[0] == "yt-dlp"
    assert invoked_binaries[1:] == ["ffmpeg", "ffmpeg"]
    assert media.transcript == SILENT_AUDIO_TRANSCRIPT
    assert len(media.key_frames) == 2
    assert not created_temp_dirs[0].exists()


def test_downloaded_media_extractor_cleans_up_temp_dir_even_on_failure(
    reference_time: datetime,
) -> None:
    created_temp_dirs: list[Path] = []

    def failing_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="download error")

    extractor = DownloadedMediaExtractor(
        subprocess_runner=failing_subprocess,
        which_fn=lambda binary: f"/usr/bin/{binary}",
        on_temp_dir_created=created_temp_dirs.append,
    )

    video = _make_persisted_video(reference_time, media_url=None)
    with pytest.raises(MediaExtractionError):
        extractor.extract(video)

    assert len(created_temp_dirs) == 1
    assert not created_temp_dirs[0].exists()


def test_downloaded_media_extractor_rejects_tiktok_photo_slideshow_before_ffmpeg(
    reference_time: datetime,
) -> None:
    subprocess_called = False

    def spy_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal subprocess_called
        subprocess_called = True
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    extractor = DownloadedMediaExtractor(
        subprocess_runner=spy_subprocess,
        which_fn=lambda binary: f"/usr/bin/{binary}",
    )
    slideshow_video = _make_persisted_video(reference_time).model_copy(
        update={"raw_url": "https://www.tiktok.com/@creator/photo/7721972984319134990"}
    )

    with pytest.raises(MediaExtractionError, match="photo slideshow"):
        extractor.extract(slideshow_video)
    assert subprocess_called is False


def test_downloaded_media_extractor_rejects_image_content_type_from_direct_url(
    reference_time: datetime,
) -> None:
    def image_http_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "image/jpeg"},
            content=b"\xff\xd8\xff\xe0notavideo",
        )

    def failing_ytdlp(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "yt-dlp"
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="no video")

    extractor = DownloadedMediaExtractor(
        http_transport=httpx.MockTransport(image_http_handler),
        subprocess_runner=failing_ytdlp,
        which_fn=lambda binary: f"/usr/bin/{binary}",
    )
    video = _make_persisted_video(
        reference_time,
        media_url="https://cdn.example.com/slide.mp4",
    )
    with pytest.raises(MediaExtractionError):
        extractor.extract(video)
