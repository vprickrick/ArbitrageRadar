"""Strict TikTok and Instagram scraper payload normalizers."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.models.domain import Platform, RawCandidateVideo

logger = logging.getLogger(__name__)

_KNOWN_TIKTOK_KEYS = frozenset(
    {
        "id",
        "text",
        "textLanguage",
        "createTime",
        "createTimeISO",
        "isAd",
        "isSponsored",
        "hasTikTokShopProduct",
        "authorMeta",
        "musicMeta",
        "webVideoUrl",
        "videoMeta",
        "diggCount",
        "shareCount",
        "playCount",
        "collectCount",
        "commentCount",
        "repostCount",
        "mentions",
        "detailedMentions",
        "hashtags",
        "effectStickers",
        "isSlideshow",
        "isPinned",
        "isAiGenerated",
        "shortDramaSeriesInfo",
        "mediaUrls",
        "input",
        "isStory",
        "searchHashtag",
        "commentsDatasetUrl",
        "submittedVideoUrl",
        "searchQuery",
        "slideshowImageLinks",
        "slideshowImages",
        "imagePost",
        "images",
        "photoMode",
        "videoUrl",
        "downloadUrl",
        "subtitleUrl",
        "isMuted",
        "locationCreated",
        "locationMeta",
        "diversificationLabels",
        "suggestedWords",
        "fromProfileSection",
    }
)

_KNOWN_INSTAGRAM_KEYS = frozenset(
    {
        "id",
        "type",
        "shortCode",
        "caption",
        "hashtags",
        "mentions",
        "url",
        "inputUrl",
        "commentsCount",
        "firstComment",
        "latestComments",
        "dimensionsHeight",
        "dimensionsWidth",
        "originalHeight",
        "originalWidth",
        "displayUrl",
        "images",
        "alt",
        "likesCount",
        "timestamp",
        "childPosts",
        "ownerFullName",
        "ownerUsername",
        "ownerId",
        "ownerProfilePicUrl",
        "paidPartnership",
        "isSponsored",
        "videoPlayCount",
        "videoViewCount",
        "fbLikeCount",
        "fbPlayCount",
        "sharesCount",
        "videoUrl",
        "audioUrl",
        "subtitleUrl",
        "videoDuration",
        "productType",
        "musicInfo",
        "isPinned",
        "isCommentsDisabled",
        "taggedUsers",
        "coauthorProducers",
        "locationName",
        "locationId",
    }
)


class PayloadNormalizationError(ValueError):
    """Raised loudly when a raw scraper payload violates required schema invariants."""


def _dedupe_clean_tags(raw_tags: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for tag in raw_tags:
        norm = tag.strip().lstrip("#").lower()
        if norm and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return tuple(cleaned)


def _dedupe_clean_mentions(raw_mentions: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for mention in raw_mentions:
        norm = mention.strip().lstrip("@").lower()
        if norm and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return tuple(cleaned)


def _parse_iso_utc(raw_iso: str) -> datetime:
    normalized = raw_iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_IMAGE_URL_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".avif", ".gif")
_INSTAGRAM_NON_VIDEO_TYPES = frozenset({"image", "sidecar", "carousel", "photo"})


def _is_likely_image_url(url: str) -> bool:
    path = url.split("?", 1)[0].split("#", 1)[0].lower()
    return path.endswith(_IMAGE_URL_EXTENSIONS)


def _first_non_empty_url(
    candidates: list[Any],
    *,
    skip_images: bool = False,
) -> str | None:
    for candidate in candidates:
        if isinstance(candidate, str):
            stripped = candidate.strip()
            if stripped.startswith(("http://", "https://")) and not (
                skip_images and _is_likely_image_url(stripped)
            ):
                return stripped
        elif isinstance(candidate, dict):
            for key in ("downloadLink", "tiktokLink", "url", "link"):
                nested = candidate.get(key)
                if isinstance(nested, str):
                    stripped = nested.strip()
                    if stripped.startswith(("http://", "https://")) and not (
                        skip_images and _is_likely_image_url(stripped)
                    ):
                        return stripped
    return None


def _log_unexpected_keys(
    platform: str,
    item_id: str,
    payload: dict[str, Any],
    known_keys: frozenset[str],
) -> None:
    unexpected = sorted(set(payload.keys()) - known_keys)
    if unexpected:
        logger.warning(
            "Unexpected %s scraper fields on item %s: %s",
            platform,
            item_id,
            ", ".join(unexpected),
        )


class _RawTikTokAuthorMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    fans: int = Field(ge=0)


class _RawTikTokHashtag(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = ""


class _RawTikTokMusicMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    musicId: str | None = None


class _RawTikTokVideoMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    height: int | None = None
    width: int | None = None
    duration: int | float | None = None
    format: str | None = None
    definition: str | None = None
    downloadAddr: str | None = None
    playAddr: str | None = None
    subtitleLinks: list[Any] | None = None
    transcriptionLink: str | None = None


class _RawTikTokSearchHashtag(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None


class _RawTikTokItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    text: str = ""
    createTime: int | None = None
    createTimeISO: str | None = None
    isAd: bool = False
    isSponsored: bool = False
    isSlideshow: bool = False
    photoMode: bool = False
    slideshowImageLinks: list[Any] | None = None
    slideshowImages: list[Any] | None = None
    imagePost: dict[str, Any] | list[Any] | None = None
    images: list[Any] | None = None
    authorMeta: _RawTikTokAuthorMeta
    musicMeta: _RawTikTokMusicMeta | None = None
    videoMeta: _RawTikTokVideoMeta | None = None
    webVideoUrl: str = Field(min_length=1)
    mediaUrls: list[str] = Field(default_factory=list)
    videoUrl: str | None = None
    downloadUrl: str | None = None
    subtitleUrl: str | None = None
    playCount: int = Field(ge=0)
    diggCount: int = Field(ge=0)
    commentCount: int = Field(ge=0)
    shareCount: int = Field(ge=0)
    hashtags: list[_RawTikTokHashtag] = Field(default_factory=list)
    mentions: list[str] = Field(default_factory=list)
    input: str | None = None
    searchHashtag: _RawTikTokSearchHashtag | None = None


class _RawInstagramItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    mentions: list[str] = Field(default_factory=list)
    url: str = Field(min_length=1)
    videoUrl: str | None = None
    subtitleUrl: str | None = None
    likesCount: int = Field(ge=-1)
    commentsCount: int = Field(ge=0)
    sharesCount: int | None = Field(default=None, ge=0)
    timestamp: str = Field(min_length=1)
    ownerId: str = Field(min_length=1)
    ownerUsername: str = Field(min_length=1)
    paidPartnership: bool | None = False
    isSponsored: bool | None = False
    videoPlayCount: int | None = Field(default=None, ge=0)
    videoViewCount: int | None = Field(default=None, ge=0)
    productType: str | None = None
    musicInfo: dict[str, Any] | None = None


def _tiktok_non_video_reason(
    raw: _RawTikTokItem,
    *,
    direct_video_url: str | None,
) -> str | None:
    """Return a diagnostic skip reason when a TikTok item is a slideshow or lacks a video stream."""
    if raw.isSlideshow:
        return "isSlideshow"
    if raw.photoMode:
        return "photoMode"
    if raw.imagePost:
        return "imagePost"
    if raw.slideshowImageLinks:
        return "slideshowImageLinks"
    if raw.slideshowImages:
        return "slideshowImages"
    if raw.images:
        return "images"
    if "/photo/" in raw.webVideoUrl.lower():
        return "photo_url"

    if direct_video_url is None:
        if raw.videoMeta is None:
            return "missing_video_meta"
        if raw.videoMeta.duration is not None and raw.videoMeta.duration <= 0:
            return "zero_duration_video"
        if raw.videoMeta.width == 0 and raw.videoMeta.height == 0:
            return "zero_dimensions_video"
        if (
            raw.videoMeta.duration is None
            and not (raw.videoMeta.format or "").strip()
            and raw.videoMeta.width is None
            and raw.videoMeta.height is None
        ):
            return "missing_video_stream"

    return None


def normalize_tiktok_item(payload: dict[str, Any]) -> RawCandidateVideo | None:
    """Validate and normalize a raw Apify TikTok item into `RawCandidateVideo`.

    Photo carousels / slideshows (`isSlideshow`, `imagePost`, `/photo/` URLs,
    populated slideshow image lists, or missing/zero-duration video streams)
    return `None` so callers skip them cleanly with diagnostic counters instead
    of passing them to Pass 2 or FFmpeg.
    """
    if not isinstance(payload, dict):
        raise PayloadNormalizationError("TikTok payload must be a JSON object")

    try:
        raw = _RawTikTokItem.model_validate(payload)
    except ValidationError as exc:
        raise PayloadNormalizationError(f"Malformed TikTok payload: {exc}") from exc

    _log_unexpected_keys("tiktok", raw.id, payload, _KNOWN_TIKTOK_KEYS)

    posted_at: datetime | None = None
    if raw.createTimeISO:
        try:
            posted_at = _parse_iso_utc(raw.createTimeISO)
        except ValueError as exc:
            raise PayloadNormalizationError(
                f"Invalid TikTok createTimeISO '{raw.createTimeISO}'"
            ) from exc
    elif raw.createTime is not None:
        posted_at = datetime.fromtimestamp(raw.createTime, tz=timezone.utc)
    else:
        raise PayloadNormalizationError(
            f"TikTok item {raw.id} missing both createTimeISO and createTime"
        )

    search_input = raw.input or (raw.searchHashtag.name if raw.searchHashtag else None)
    sound_id = raw.musicMeta.musicId if raw.musicMeta and raw.musicMeta.musicId else None

    media_candidates: list[Any] = [
        *raw.mediaUrls,
        raw.videoUrl,
        raw.downloadUrl,
    ]
    subtitle_candidates: list[Any] = [raw.subtitleUrl]
    if raw.videoMeta is not None:
        media_candidates.extend([raw.videoMeta.downloadAddr, raw.videoMeta.playAddr])
        subtitle_candidates.append(raw.videoMeta.transcriptionLink)
        if raw.videoMeta.subtitleLinks:
            subtitle_candidates.extend(raw.videoMeta.subtitleLinks)

    media_url = _first_non_empty_url(media_candidates, skip_images=True)
    subtitle_url = _first_non_empty_url(subtitle_candidates)

    skip_reason = _tiktok_non_video_reason(raw, direct_video_url=media_url)
    if skip_reason is not None:
        logger.info(
            "Skipping TikTok slideshow/non-video item %s (reason=%s)",
            raw.id,
            skip_reason,
        )
        return None

    return RawCandidateVideo(
        platform=Platform.TIKTOK,
        video_id=raw.id,
        creator_id=raw.authorMeta.id,
        creator_handle=raw.authorMeta.name,
        creator_follower_count=raw.authorMeta.fans,
        views=raw.playCount,
        likes=raw.diggCount,
        comments=raw.commentCount,
        shares=raw.shareCount,
        shares_available=True,
        posted_at=posted_at,
        raw_url=raw.webVideoUrl,
        caption=raw.text,
        hashtags=_dedupe_clean_tags([h.name for h in raw.hashtags]),
        mentions=_dedupe_clean_mentions(raw.mentions),
        sound_id=sound_id,
        search_input=search_input,
        is_sponsored=bool(raw.isAd or raw.isSponsored),
        media_type="video",
        media_url=media_url,
        subtitle_url=subtitle_url,
    )


def normalize_instagram_item(payload: dict[str, Any]) -> RawCandidateVideo | None:
    """Validate and normalize a raw Apify Instagram item into `RawCandidateVideo`.

    Non-video/viewless media types (e.g. `Sidecar` carousels or `Image` posts without
    `videoPlayCount`/`videoViewCount`) return `None` so callers can cleanly skip them
    without corrupting video scoring. `type == "Video"` items missing both view fields
    fail loudly with `PayloadNormalizationError`.
    """
    if not isinstance(payload, dict):
        raise PayloadNormalizationError("Instagram payload must be a JSON object")

    try:
        raw = _RawInstagramItem.model_validate(payload)
    except ValidationError as exc:
        raise PayloadNormalizationError(f"Malformed Instagram payload: {exc}") from exc

    _log_unexpected_keys("instagram", raw.id, payload, _KNOWN_INSTAGRAM_KEYS)

    if raw.type.strip().lower() in _INSTAGRAM_NON_VIDEO_TYPES:
        return None

    if raw.videoPlayCount is not None and (
        raw.videoPlayCount > 0 or raw.videoViewCount is None
    ):
        views: int | None = raw.videoPlayCount
    else:
        views = raw.videoViewCount

    if views is None:
        if raw.type.strip().lower() != "video":
            return None
        raise PayloadNormalizationError(
            f"Instagram Video item {raw.id} is missing both videoPlayCount and videoViewCount"
        )

    try:
        posted_at = _parse_iso_utc(raw.timestamp)
    except ValueError as exc:
        raise PayloadNormalizationError(
            f"Invalid Instagram timestamp '{raw.timestamp}'"
        ) from exc

    sound_id: str | None = None
    if isinstance(raw.musicInfo, dict):
        raw_audio_id = raw.musicInfo.get("audio_id") or raw.musicInfo.get("id")
        if raw_audio_id is not None:
            sound_id = str(raw_audio_id)

    media_url = _first_non_empty_url([raw.videoUrl])
    subtitle_url = _first_non_empty_url([raw.subtitleUrl])
    shares_available = raw.sharesCount is not None
    shares = raw.sharesCount if raw.sharesCount is not None else 0

    return RawCandidateVideo(
        platform=Platform.INSTAGRAM,
        video_id=raw.id,
        creator_id=raw.ownerId,
        creator_handle=raw.ownerUsername,
        creator_follower_count=None,
        views=views,
        likes=max(raw.likesCount, 0),
        comments=raw.commentsCount,
        shares=shares,
        shares_available=shares_available,
        posted_at=posted_at,
        raw_url=raw.url,
        caption=raw.caption,
        hashtags=_dedupe_clean_tags(raw.hashtags),
        mentions=_dedupe_clean_mentions(raw.mentions),
        sound_id=sound_id,
        search_input=None,
        is_sponsored=bool(raw.paidPartnership or raw.isSponsored),
        media_type=raw.productType or raw.type.lower(),
        media_url=media_url,
        subtitle_url=subtitle_url,
    )
