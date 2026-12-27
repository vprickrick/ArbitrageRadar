"""Unit tests for TikTok and Instagram strict payload normalizers."""

from __future__ import annotations

import json
import logging

import pytest

from src.models.domain import CreatorProfileSnapshot, NicheConfig, Platform
from src.scoring.video_scorer import score_video
from src.scrapers.normalizers import (
    PayloadNormalizationError,
    normalize_instagram_item,
    normalize_tiktok_item,
)
from tests.conftest import RAW_FIXTURES_DIR, TEST_FIXTURES_DIR


def test_tiktok_real_fixture_all_101_items_normalize() -> None:
    raw_items = json.loads(
        (RAW_FIXTURES_DIR / "tiktok_sample.json").read_text(encoding="utf-8")
    )
    assert len(raw_items) == 101

    normalized = [normalize_tiktok_item(item) for item in raw_items]
    assert len(normalized) == 101
    assert all(item.platform == Platform.TIKTOK for item in normalized)
    assert all(item.shares_available is True for item in normalized)

    # 7 isAd=True + 1 disjoint isSponsored=True -> 8 total is_sponsored=True
    sponsored_ids = {item.video_id for item in normalized if item.is_sponsored}
    assert len(sponsored_ids) == 8
    assert "7721057957546347807" in sponsored_ids  # isSponsored=True, isAd=False
    assert "7647048720181202190" in sponsored_ids  # isAd=True, isSponsored=False

    # Record missing `input` & `searchHashtag` still normalizes cleanly
    by_id = {item.video_id: item for item in normalized}
    no_input_item = by_id["7710864310758591774"]
    assert no_input_item.search_input is None
    assert no_input_item.creator_handle == "1percentdaily12"
    assert no_input_item.creator_follower_count == 82_000
    assert no_input_item.views == 3_800_000

    # Mentions strip leading `@`, hashtags are lowercased & deduplicated
    first = by_id["7721972984319134990"]
    assert first.mentions == ("mj",)
    dup_tag_item = by_id["7517227615535533334"]
    assert dup_tag_item.hashtags.count("forupage") == 1


def test_tiktok_malformed_payload_fails_loudly() -> None:
    with pytest.raises(PayloadNormalizationError):
        normalize_tiktok_item({"id": "123", "playCount": 100})  # missing authorMeta & url

    with pytest.raises(PayloadNormalizationError):
        normalize_tiktok_item(
            {
                "id": "123",
                "authorMeta": {"id": "c1", "name": "handle", "fans": 100},
                "webVideoUrl": "https://www.tiktok.com/@handle/video/123",
                "playCount": 500,
                "diggCount": 10,
                "commentCount": 1,
                "shareCount": 1,
                # missing both createTimeISO and createTime
            }
        )


def test_instagram_real_sidecar_fixture_skipped_cleanly() -> None:
    raw_items = json.loads(
        (RAW_FIXTURES_DIR / "instagram_sample.json").read_text(encoding="utf-8")
    )
    assert len(raw_items) == 1
    assert raw_items[0]["type"] == "Sidecar"
    assert normalize_instagram_item(raw_items[0]) is None


def test_instagram_reel_normalizes_and_handles_hidden_likes() -> None:
    raw_items = json.loads(
        (TEST_FIXTURES_DIR / "instagram_reels_sample.json").read_text(encoding="utf-8")
    )
    normalized = [normalize_instagram_item(item) for item in raw_items]

    # 3 Video reels + 1 Sidecar (None)
    assert normalized[3] is None
    reel_1 = normalized[0]
    reel_2 = normalized[1]
    reel_spon = normalized[2]

    assert reel_1 is not None
    assert reel_1.platform == Platform.INSTAGRAM
    assert reel_1.views == 145_000
    assert reel_1.creator_follower_count is None
    assert reel_1.shares == 0
    assert reel_1.shares_available is False
    assert reel_1.is_sponsored is False
    assert reel_1.sound_id == "ig_audio_9001"

    # Hidden likes (-1) clamped to 0; falls back to videoViewCount when videoPlayCount absent
    assert reel_2 is not None
    assert reel_2.views == 12_000
    assert reel_2.likes == 0

    assert reel_spon is not None
    assert reel_spon.is_sponsored is True


def test_instagram_malformed_video_missing_views_fails_loudly() -> None:
    malformed_video = {
        "id": "999",
        "type": "Video",
        "url": "https://www.instagram.com/reel/abc/",
        "likesCount": 100,
        "commentsCount": 5,
        "timestamp": "2026-12-20T00:00:00.000Z",
        "ownerId": "owner1",
        "ownerUsername": "creator1",
        # missing both videoPlayCount and videoViewCount
    }
    with pytest.raises(PayloadNormalizationError, match="videoPlayCount"):
        normalize_instagram_item(malformed_video)


def test_instagram_shares_count_wired_and_known_keys_emit_no_warnings(
    caplog: pytest.LogCaptureFixture,
    target_niche: NicheConfig,
) -> None:
    raw_items = json.loads(
        (TEST_FIXTURES_DIR / "instagram_reels_sample.json").read_text(encoding="utf-8")
    )
    live_style_reel = dict(raw_items[0])
    live_style_reel["sharesCount"] = 615
    live_style_reel["fbLikeCount"] = 120
    live_style_reel["fbPlayCount"] = 4_500

    with caplog.at_level(logging.WARNING):
        normalized = normalize_instagram_item(live_style_reel)

    assert normalized is not None
    assert normalized.shares == 615
    assert normalized.shares_available is True
    assert "Unexpected instagram scraper fields" not in caplog.text

    # Explicit zero sharesCount still marks shares_available=True
    zero_shares = dict(live_style_reel, sharesCount=0)
    normalized_zero = normalize_instagram_item(zero_shares)
    assert normalized_zero is not None
    assert normalized_zero.shares == 0
    assert normalized_zero.shares_available is True

    # Verify organic 1M-view / 18k-comment Instagram Reel is NOT flagged ad_suspect,
    # whereas paidPartnership=True IS flagged with sponsored_flag
    creator = CreatorProfileSnapshot(
        platform=Platform.INSTAGRAM,
        creator_id=normalized.creator_id,
        handle=normalized.creator_handle,
        follower_count=20_000,
        recent_views=(5_000, 6_000, 7_000, 8_000, 9_000),
        fetched_at=normalized.posted_at,
    )
    organic_big = normalized.model_copy(
        update={"views": 1_039_176, "comments": 18_050, "shares": 0, "is_sponsored": False}
    )
    organic_score = score_video(organic_big, creator, target_niche)
    assert organic_score.is_ad_suspect is False
    assert organic_score.engagement_rate == pytest.approx(18_050 / 1_039_176)

    sponsored_big = organic_big.model_copy(update={"is_sponsored": True})
    sponsored_score = score_video(sponsored_big, creator, target_niche)
    assert sponsored_score.is_ad_suspect is True
    assert sponsored_score.ad_suspect_reasons == ("sponsored_flag",)


def test_tiktok_slideshow_skipped_cleanly_without_unexpected_key_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_items = json.loads(
        (RAW_FIXTURES_DIR / "tiktok_sample.json").read_text(encoding="utf-8")
    )
    slideshow_item = dict(raw_items[0])
    slideshow_item["isSlideshow"] = True
    slideshow_item["searchQuery"] = "ai workflow automation"
    slideshow_item["slideshowImageLinks"] = [{"tiktokLink": "https://cdn.example/slide1.jpg"}]

    with caplog.at_level(logging.WARNING):
        result = normalize_tiktok_item(slideshow_item)

    assert result is None
    assert "Unexpected tiktok scraper fields" not in caplog.text


def test_tiktok_image_post_photo_url_and_missing_video_stream_skipped_cleanly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_items = json.loads(
        (RAW_FIXTURES_DIR / "tiktok_sample.json").read_text(encoding="utf-8")
    )
    base = dict(raw_items[0])

    # Variant 1: imagePost carousel (isSlideshow=False)
    image_post = dict(
        base,
        id="tt-image-post-1",
        isSlideshow=False,
        imagePost={"images": [{"imageURL": {"urlList": ["https://cdn.example/1.jpg"]}}]},
    )

    # Variant 2: /photo/ URL
    photo_url = dict(
        base,
        id="tt-photo-url-2",
        isSlideshow=False,
        webVideoUrl="https://www.tiktok.com/@creator/photo/7721972984319134990",
    )

    # Variant 3: zero-duration / missing video stream with image-only mediaUrls
    zero_duration = dict(
        base,
        id="tt-zero-dur-3",
        isSlideshow=False,
        mediaUrls=["https://cdn.example/slide_01.jpeg"],
        videoMeta={"height": 0, "width": 0, "duration": 0, "format": ""},
    )

    # Variant 4: missing videoMeta entirely and no direct video URL
    missing_meta = dict(base, id="tt-no-meta-4", isSlideshow=False)
    missing_meta.pop("videoMeta", None)

    with caplog.at_level(logging.WARNING):
        for payload in (image_post, photo_url, zero_duration, missing_meta):
            assert normalize_tiktok_item(payload) is None

    # Profile-scraped TikTok items carrying `fromProfileSection` must not emit warnings
    profile_item = dict(base, fromProfileSection="videos")
    with caplog.at_level(logging.WARNING):
        normalized_profile = normalize_tiktok_item(profile_item)
    assert normalized_profile is not None
    assert "Unexpected tiktok scraper fields" not in caplog.text


def test_instagram_non_video_with_zero_views_skipped_and_view_count_fallback() -> None:
    raw_items = json.loads(
        (TEST_FIXTURES_DIR / "instagram_reels_sample.json").read_text(encoding="utf-8")
    )
    # Static Image / Sidecar with stray videoPlayCount=0 must still be skipped
    sidecar_zero = dict(raw_items[3], videoPlayCount=0, videoViewCount=0)
    assert normalize_instagram_item(sidecar_zero) is None

    # Video with videoPlayCount=0 and populated videoViewCount falls back cleanly
    reel_fallback = dict(raw_items[0], videoPlayCount=0, videoViewCount=42_500)
    normalized = normalize_instagram_item(reel_fallback)
    assert normalized is not None
    assert normalized.views == 42_500
