"""Unit tests for the live async Apify 2-pass adapter using mocked httpx responses."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from src.db.repository import InMemoryRepository
from src.models.domain import (
    BaselineResult,
    CreatorProfileSnapshot,
    NicheConfig,
    Platform,
    TargetType,
    WatchTarget,
)
from src.pipeline.ingestion import run_niche_scan
from src.scrapers.apify_adapter import (
    ApifyAuthError,
    ApifyScraperAdapter,
    Pass2BudgetExceededError,
)
from src.scrapers.normalizers import normalize_instagram_item, normalize_tiktok_item
from tests.conftest import RAW_FIXTURES_DIR, TEST_FIXTURES_DIR


def _load_json(path: Any) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_apify_pass1_caps_max_candidates_uses_env_actor_and_bearer_auth(
    reference_time: datetime,
) -> None:
    tiktok_items = _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json")
    assert len(tiktok_items) > 20

    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        # Simulate Apify over-returning all 101 items even though we requested 12
        return httpx.Response(200, json=tiktok_items)

    adapter = ApifyScraperAdapter(
        api_token="apify-secret-token",
        tiktok_actor="custom-org~tiktok-fast",
        max_candidates=12,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=2,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="#fyp",
    )

    candidates = adapter.fetch_candidates(
        target,
        since=reference_time - timedelta(days=30),
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.method == "POST"
    assert "/v2/actors/custom-org~tiktok-fast/run-sync-get-dataset-items" in str(req.url)
    assert req.headers["Authorization"] == "Bearer apify-secret-token"
    body = json.loads(req.content.decode("utf-8"))
    assert body["hashtags"] == ["fyp"]
    assert body["resultsPerPage"] == 12
    # Hard Pass-1 cap strictly enforces <= max_candidates
    assert len(candidates) == 12


def test_apify_pass1_instagram_skips_sidecar_and_captures_media_and_subtitle_urls(
    reference_time: datetime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_sidecar = _load_json(RAW_FIXTURES_DIR / "instagram_sample.json")
    raw_reels = _load_json(TEST_FIXTURES_DIR / "instagram_reels_sample.json")
    # Enrich first reel with direct videoUrl + unexpected diagnostic field
    enriched_reel = dict(raw_reels[0])
    enriched_reel["videoUrl"] = "https://cdn.instagram.example/reel_1.mp4"
    enriched_reel["subtitleUrl"] = "https://cdn.instagram.example/reel_1.vtt"
    enriched_reel["brandNewApifyField"] = "diagnostic-check"

    combined_payload = [raw_sidecar[0], enriched_reel]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=combined_payload)

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        instagram_actor="apify~instagram-scraper",
        max_candidates=20,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=2,
        niche_id=1,
        platform=Platform.INSTAGRAM,
        target_type=TargetType.HASHTAG,
        query_value="aiautomation",
    )

    with caplog.at_level(logging.WARNING):
        candidates = adapter.fetch_candidates(
            target,
            since=reference_time - timedelta(days=30),
        )

    assert adapter.skipped_non_video_count == 1
    assert len(candidates) == 1
    assert candidates[0].media_url == "https://cdn.instagram.example/reel_1.mp4"
    assert candidates[0].subtitle_url == "https://cdn.instagram.example/reel_1.vtt"
    assert "brandNewApifyField" in caplog.text


def test_tiktok_normalizer_captures_media_and_subtitle_urls_and_logs_unexpected_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tiktok_items = _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json")
    item = dict(tiktok_items[0])
    item["mediaUrls"] = ["https://cdn.tiktok.example/video_1.mp4"]
    item["videoMeta"] = dict(item["videoMeta"])
    item["videoMeta"]["transcriptionLink"] = "https://cdn.tiktok.example/sub_1.vtt"
    item["experimentalFlag"] = True

    with caplog.at_level(logging.WARNING):
        candidate = normalize_tiktok_item(item)

    assert candidate.media_url == "https://cdn.tiktok.example/video_1.mp4"
    assert candidate.subtitle_url == "https://cdn.tiktok.example/sub_1.vtt"
    assert "experimentalFlag" in caplog.text

    # Also verify Instagram normalizer accepts valid video without unexpected warnings
    ig_reel = _load_json(TEST_FIXTURES_DIR / "instagram_reels_sample.json")[0]
    normalized_ig = normalize_instagram_item(ig_reel)
    assert normalized_ig is not None
    assert normalized_ig.media_url is None


def _recent_tiktok_items(
    items: list[dict[str, Any]],
    *,
    since: datetime,
) -> list[dict[str, Any]]:
    recent: list[dict[str, Any]] = []
    for item in items:
        iso = item.get("createTimeISO")
        if not iso:
            continue
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if dt >= since:
            recent.append(item)
    return recent


def test_apify_retries_429_and_5xx_with_exponential_backoff_and_fails_loudly_on_401_403(
    reference_time: datetime,
) -> None:
    since = reference_time - timedelta(days=30)
    tiktok_items = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=since,
    )[:3]
    assert len(tiktok_items) == 3
    attempts = {"count": 0}
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="rate limited")
        if attempts["count"] == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json=tiktok_items)

    adapter = ApifyScraperAdapter(
        api_token="valid-token",
        max_candidates=5,
        max_retries=3,
        backoff_base_seconds=1.0,
        transport=httpx.MockTransport(flaky_handler),
        sleep_fn=fake_sleep,
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=2,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="fyp",
    )
    results = adapter.fetch_candidates(target, since=reference_time - timedelta(days=30))
    assert len(results) == 3
    assert attempts["count"] == 3
    # 1st retry honored Retry-After=2.0, 2nd retry used exponential backoff 1.0 * 2^1 = 2.0
    assert sleep_delays == [2.0, 2.0]

    # Auth errors (401 and 403) MUST fail immediately with 0 retries
    for status_code in (401, 403):
        auth_calls = {"count": 0}
        auth_sleeps: list[float] = []

        async def _record_sleep(d: float) -> None:
            auth_sleeps.append(d)

        def auth_handler(_request: httpx.Request, code: int = status_code) -> httpx.Response:
            auth_calls["count"] += 1
            return httpx.Response(code, text="Unauthorized")

        bad_adapter = ApifyScraperAdapter(
            api_token="bad-token",
            transport=httpx.MockTransport(auth_handler),
            sleep_fn=_record_sleep,
        )
        with pytest.raises(ApifyAuthError):
            bad_adapter.fetch_candidates(target, since=reference_time - timedelta(days=14))
        assert auth_calls["count"] == 1
        assert auth_sleeps == []


def test_pass2_creator_cache_skip_logic_and_hard_budget_cap(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    tiktok_items = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=reference_time - timedelta(days=target_niche.recency_days),
    )
    # Pick 4 recent distinct creators above target_niche.min_views from real TikTok fixture
    high_view_items: list[dict[str, Any]] = []
    seen_creators: set[str] = set()
    for item in tiktok_items:
        cid = item["authorMeta"]["id"]
        if item["playCount"] >= target_niche.min_views and cid not in seen_creators:
            seen_creators.add(cid)
            high_view_items.append(item)
        if len(high_view_items) == 4:
            break
    assert len(high_view_items) == 4

    # Pre-cache the 1st creator in repo within CREATOR_CACHE_HOURS (2 hours ago)
    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    cached_item = high_view_items[0]
    repo.upsert_creator(
        CreatorProfileSnapshot(
            platform=Platform.TIKTOK,
            creator_id=cached_item["authorMeta"]["id"],
            handle=cached_item["authorMeta"]["name"],
            follower_count=cached_item["authorMeta"]["fans"],
            recent_views=(15_000, 18_000, 20_000, 22_000, 25_000),
            fetched_at=reference_time - timedelta(hours=2),
        ),
        BaselineResult(
            median_recent_views=18_000,
            sample_size=5,
            excluded_outliers=2,
            low_sample_baseline=False,
        ),
    )

    # Pre-cache the 2nd creator as STALE (30 hours ago > 24h) -> must NOT be skipped
    stale_item = high_view_items[1]
    repo.upsert_creator(
        CreatorProfileSnapshot(
            platform=Platform.TIKTOK,
            creator_id=stale_item["authorMeta"]["id"],
            handle=stale_item["authorMeta"]["name"],
            follower_count=stale_item["authorMeta"]["fans"],
            recent_views=(10_000,),
            fetched_at=reference_time - timedelta(hours=30),
        ),
        BaselineResult(
            median_recent_views=10_000,
            sample_size=1,
            excluded_outliers=0,
            low_sample_baseline=True,
        ),
    )

    pass2_requested_profiles: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "hashtags" in body:
            return httpx.Response(200, json=high_view_items)
        # Pass-2 profile request
        handle = body["profiles"][0]
        pass2_requested_profiles.append(handle)
        match = next(i for i in high_view_items if i["authorMeta"]["name"] == handle)
        return httpx.Response(200, json=[match])

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_candidates=10,
        max_creators_pass2=2,
        creator_cache_hours=24,
        repo=repo,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=target_niche.id,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="fyp",
    )

    summary = run_niche_scan(
        target_niche,
        [target],
        adapter,
        repo,
        reference_time=reference_time,
        max_candidates=10,
        max_creators_pass2=2,
        creator_cache_hours=24,
    )

    assert summary.items_scraped_pass1 == 4
    assert summary.pass1_survivors == 4
    # 1 creator skipped from fresh 24h cache, 2 fetched live (hit cap), 1 capped & skipped
    assert summary.pass2_creators_cached_skipped == 1
    assert summary.pass2_creators_fetched == 2
    assert summary.pass2_creators_capped == 1
    assert adapter.pass2_live_calls == 2
    assert cached_item["authorMeta"]["name"] not in pass2_requested_profiles

    # Calling adapter directly once budget is exhausted raises Pass2BudgetExceededError
    with pytest.raises(Pass2BudgetExceededError):
        adapter.fetch_creator_baseline(Platform.TIKTOK, "brand-new-creator-999")


def test_apify_pass2_instagram_profile_details_normalization(
    reference_time: datetime,
) -> None:
    requests_made: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_made.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=[
                {
                    "id": "ig_900",
                    "username": "workflow_lab",
                    "followersCount": 9_400,
                    "latestPosts": [
                        {"id": "p1", "videoPlayCount": 140_000, "timestamp": "2026-12-22T10:00:00Z"},
                        {"id": "p2", "videoViewCount": 3_200, "timestamp": "2026-12-21T10:00:00Z"},
                        {"id": "p3", "type": "Image", "timestamp": "2026-12-20T10:00:00Z"},
                    ],
                    "latestIgtvVideos": [
                        {"id": "p4", "videoPlayCount": 4_100, "timestamp": "2026-12-19T10:00:00Z"},
                        # Duplicate id `p1` must not be double-counted
                        {"id": "p1", "videoPlayCount": 140_000, "timestamp": "2026-12-22T10:00:00Z"},
                    ],
                }
            ],
        )

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    profile = adapter.fetch_creator_baseline(Platform.INSTAGRAM, "ig_900", limit=15)
    assert profile.platform == Platform.INSTAGRAM
    assert profile.creator_id == "ig_900"
    assert profile.handle == "workflow_lab"
    assert profile.follower_count == 9_400
    assert profile.recent_views == (140_000, 3_200, 4_100)
    # Reused embedded profile fields -> ONLY 1 Apify actor call made
    assert len(requests_made) == 1


def test_apify_pass2_instagram_reels_fallback_when_details_lack_video_views(
    reference_time: datetime,
) -> None:
    requests_made: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_made.append(body)
        if body.get("resultsType") == "details":
            # Matches live @heidii.mp4 behavior: followersCount present, no video views in latestPosts
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "42291625792",
                        "username": "heidii.mp4",
                        "followersCount": 208_503,
                        "latestPosts": [
                            {"id": "img-1", "type": "Image"},
                            {"id": "sidecar-2", "type": "Sidecar"},
                        ],
                    }
                ],
            )
        # Fallback capped Reels posts call (`/{handle}/reels/`)
        return httpx.Response(
            200,
            json=[
                {"id": f"reel-{i}", "videoPlayCount": 10_000 + i * 1_000, "timestamp": f"2026-12-{22 - i:02d}T12:00:00Z"}
                for i in range(12)
            ],
        )

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    profile = adapter.fetch_creator_baseline(Platform.INSTAGRAM, "42291625792", limit=12)

    assert len(requests_made) == 2
    assert requests_made[0]["resultsType"] == "details"
    assert requests_made[1]["resultsType"] == "posts"
    assert requests_made[1]["directUrls"] == ["https://www.instagram.com/heidii.mp4/reels/"]
    assert requests_made[1]["resultsLimit"] == 12
    assert profile.follower_count == 208_503
    assert len(profile.recent_views) == 12
    assert profile.recent_views[0] == 10_000


def test_apify_pass1_tiktok_skips_slideshows_and_keeps_download_videos_false(
    reference_time: datetime,
) -> None:
    since = reference_time - timedelta(days=14)
    recent_tt = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=since,
    )[:2]
    slideshow = dict(recent_tt[0], id="slideshow-999", isSlideshow=True, slideshowImageLinks=[])
    real_video = dict(recent_tt[1], searchQuery="ai workflow automation")

    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=[slideshow, real_video])

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_candidates=10,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=1,
        platform=Platform.TIKTOK,
        target_type=TargetType.KEYWORD,
        query_value="ai workflow automation",
    )

    candidates = adapter.fetch_candidates(target, since=since)
    assert captured_bodies[0]["shouldDownloadVideos"] is False
    assert adapter.skipped_non_video_count == 1
    assert adapter.skipped_slideshow_count == 1
    assert [c.video_id for c in candidates] == [real_video["id"]]


def test_apify_pass1_skips_all_tiktok_slideshow_variants_before_pass2(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    since = reference_time - timedelta(days=target_niche.recency_days)
    recent_tt = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=since,
    )
    high_view_tt = [item for item in recent_tt if item["playCount"] >= target_niche.min_views][:4]
    assert len(high_view_tt) == 4

    # 3 distinct slideshow / missing-stream variants + 1 real video
    slide_flag = dict(high_view_tt[0], id="slide-flag-1", isSlideshow=True)
    slide_image_post = dict(
        high_view_tt[1],
        id="slide-imgpost-2",
        isSlideshow=False,
        imagePost={"images": [{"url": "https://cdn.example/slide.jpg"}]},
    )
    slide_missing_stream = dict(
        high_view_tt[2],
        id="slide-nostream-3",
        isSlideshow=False,
        videoMeta={"height": 0, "width": 0, "duration": 0, "format": ""},
    )
    real_video = dict(high_view_tt[3])

    pass2_profiles: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "searchQueries" in body:
            return httpx.Response(
                200,
                json=[slide_flag, slide_image_post, slide_missing_stream, real_video],
            )
        handle = body["profiles"][0]
        pass2_profiles.append(handle)
        return httpx.Response(200, json=[real_video])

    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_candidates=10,
        max_creators_pass2=5,
        repo=repo,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=target_niche.id,
        platform=Platform.TIKTOK,
        target_type=TargetType.KEYWORD,
        query_value="ai workflow automation",
    )

    summary = run_niche_scan(
        target_niche,
        [target],
        adapter,
        repo,
        reference_time=reference_time,
        max_candidates=10,
        max_creators_pass2=5,
    )

    assert adapter.skipped_slideshow_count == 3
    assert adapter.skipped_non_video_count == 3
    assert summary.skipped_slideshows == 3
    assert summary.skipped_non_video == 3
    assert summary.items_scraped_pass1 == 1
    assert summary.pass1_survivors == 1
    assert summary.pass2_creators_fetched == 1
    # Only the real video's creator reached Pass 2; slideshow creators were never fetched
    assert pass2_profiles == [real_video["authorMeta"]["name"]]


def test_instagram_pass2_excludes_static_posts_uses_view_fallback_and_flags_low_sample(
    reference_time: datetime,
) -> None:
    from src.scoring.baseline import compute_creator_baseline

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "id": "ig_mixed_1",
                    "username": "carousel_heavy_creator",
                    "followersCount": 14_000,
                    "latestPosts": [
                        # Static image & carousel posts (including stray 0 counts) must be excluded
                        {"id": "img1", "type": "Image", "timestamp": "2026-12-22T12:00:00Z"},
                        {"id": "car1", "type": "Sidecar", "videoPlayCount": 0, "timestamp": "2026-12-22T10:00:00Z"},
                        {"id": "img2", "type": "Image", "videoViewCount": 0, "timestamp": "2026-12-21T12:00:00Z"},
                        {"id": "car2", "type": "Sidecar", "timestamp": "2026-12-21T08:00:00Z"},
                        {"id": "img3", "type": "Image", "timestamp": "2026-12-20T12:00:00Z"},
                        # Only 3 real video posts: 1 uses videoPlayCount, 2 fall back to videoViewCount
                        {
                            "id": "vid1",
                            "type": "Video",
                            "videoPlayCount": 18_000,
                            "videoViewCount": 11_000,
                            "timestamp": "2026-12-20T09:00:00Z",
                        },
                        {
                            "id": "vid2",
                            "type": "Video",
                            "videoPlayCount": None,
                            "videoViewCount": 6_400,
                            "timestamp": "2026-12-19T09:00:00Z",
                        },
                        {
                            "id": "vid3",
                            "type": "Video",
                            "videoPlayCount": 0,
                            "videoViewCount": 9_200,
                            "timestamp": "2026-12-18T09:00:00Z",
                        },
                    ],
                }
            ],
        )

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    profile = adapter.fetch_creator_baseline(Platform.INSTAGRAM, "ig_mixed_1", limit=15)

    assert profile.recent_views == (18_000, 6_400, 9_200)
    baseline = compute_creator_baseline(profile.recent_views)
    assert baseline.sample_size == 3
    assert baseline.excluded_outliers == 0
    assert baseline.median_recent_views == 9_200
    assert baseline.low_sample_baseline is True


def test_tiktok_pass2_uses_creator_handle_and_falls_back_to_bare_numeric_id(
    reference_time: datetime,
) -> None:
    sample_item = _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json")[0]
    requested_profiles: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requested_profiles.append(body["profiles"])
        return httpx.Response(200, json=[sample_item])

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_creators_pass2=5,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )

    # 1. Explicit handle (with leading @) -> bare username sent to `profiles`
    adapter.fetch_creator_baseline(
        Platform.TIKTOK,
        "7505684336444900382",
        limit=10,
        creator_handle="@dating_psych_coach",
    )
    # 2. URL-shaped handle -> bare username extracted (never `tiktok.com/@...`)
    adapter.fetch_creator_baseline(
        Platform.TIKTOK,
        "7505684336444900383",
        limit=10,
        creator_handle="https://www.tiktok.com/@mindset_daily/video/12345",
    )
    # 3. Unknown handle -> falls back to bare numeric creator_id (never prefixed with `@` or URL)
    adapter.fetch_creator_baseline(
        Platform.TIKTOK,
        "7505684336444900384",
        limit=10,
    )

    assert requested_profiles == [
        ["dating_psych_coach"],
        ["mindset_daily"],
        ["7505684336444900384"],
    ]


def test_pass2_skips_failed_or_empty_creator_and_continues_remaining_survivors(
    target_niche: NicheConfig,
    reference_time: datetime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    since = reference_time - timedelta(days=target_niche.recency_days)
    recent_tt = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=since,
    )
    # Pick 2 distinct high-view creators; give the failing creator 2 survivor videos
    # so we verify all of that creator's videos are skipped without retrying Pass 2.
    distinct_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in recent_tt:
        cid = item["authorMeta"]["id"]
        if item["playCount"] >= target_niche.min_views and cid not in seen_ids:
            seen_ids.add(cid)
            distinct_items.append(item)
        if len(distinct_items) == 2:
            break
    assert len(distinct_items) == 2

    failing_vid_1 = dict(distinct_items[0], id="fail-vid-1", playCount=900_000)
    failing_vid_2 = dict(distinct_items[0], id="fail-vid-2", playCount=800_000)
    healthy_vid = dict(distinct_items[1], id="healthy-vid-1", playCount=500_000)
    failing_handle = failing_vid_1["authorMeta"]["name"]
    healthy_handle = healthy_vid["authorMeta"]["name"]

    pass2_requested_profiles: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "hashtags" in body:
            return httpx.Response(200, json=[failing_vid_1, failing_vid_2, healthy_vid])
        profile = body["profiles"][0]
        pass2_requested_profiles.append(profile)
        if profile == failing_handle:
            # Simulates private/deleted/region-locked TikTok account returning 0 items
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=[healthy_vid])

    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_candidates=10,
        max_creators_pass2=5,
        repo=repo,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )
    target = WatchTarget(
        id=1,
        niche_id=target_niche.id,
        platform=Platform.TIKTOK,
        target_type=TargetType.HASHTAG,
        query_value="datingpsychology",
    )

    with caplog.at_level(logging.WARNING):
        summary = run_niche_scan(
            target_niche,
            [target],
            adapter,
            repo,
            reference_time=reference_time,
            max_candidates=10,
            max_creators_pass2=5,
        )

    assert summary.items_scraped_pass1 == 3
    assert summary.pass1_survivors == 3
    assert summary.pass2_creators_failed == 1
    assert summary.pass2_creators_fetched == 1
    assert summary.items_enriched_pass2 == 1
    assert summary.videos_inserted == 1
    assert pass2_requested_profiles == [failing_handle, healthy_handle]
    assert (Platform.TIKTOK, "healthy-vid-1") in repo.videos
    assert (Platform.TIKTOK, "fail-vid-1") not in repo.videos
    assert (Platform.TIKTOK, "fail-vid-2") not in repo.videos
    assert "Pass-2 lookup failed" in caplog.text

    # Systemic ApifyAuthError (HTTP 401) must still fail loudly instead of being swallowed
    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "hashtags" in body:
            return httpx.Response(200, json=[healthy_vid])
        return httpx.Response(401, text="Unauthorized")

    auth_repo = InMemoryRepository()
    auth_repo.add_niche(target_niche)
    auth_adapter = ApifyScraperAdapter(
        api_token="bad-token",
        max_candidates=10,
        max_creators_pass2=5,
        repo=auth_repo,
        transport=httpx.MockTransport(auth_fail_handler),
        clock_fn=lambda: reference_time,
    )
    with pytest.raises(ApifyAuthError):
        run_niche_scan(
            target_niche,
            [target],
            auth_adapter,
            auth_repo,
            reference_time=reference_time,
        )


def test_apify_pass1_creator_watchlist_supports_tiktok_and_instagram_handles_and_urls(
    reference_time: datetime,
) -> None:
    tiktok_item = _recent_tiktok_items(
        _load_json(RAW_FIXTURES_DIR / "tiktok_sample.json"),
        since=reference_time - timedelta(days=30),
    )[0]
    ig_reel = _load_json(TEST_FIXTURES_DIR / "instagram_reels_sample.json")[0]
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if "profiles" in body:
            return httpx.Response(200, json=[tiktok_item])
        return httpx.Response(200, json=[ig_reel])

    adapter = ApifyScraperAdapter(
        api_token="apify-token",
        max_candidates=15,
        transport=httpx.MockTransport(handler),
        clock_fn=lambda: reference_time,
    )

    tt_target = WatchTarget(
        id=101,
        niche_id=1,
        platform=Platform.TIKTOK,
        target_type=TargetType.CREATOR,
        query_value="https://www.tiktok.com/@small_protein_baker/",
    )
    ig_target = WatchTarget(
        id=102,
        niche_id=1,
        platform=Platform.INSTAGRAM,
        target_type=TargetType.CREATOR,
        query_value="@small_bakery_founder",
    )

    tt_candidates = adapter.fetch_candidates(tt_target, since=reference_time - timedelta(days=30))
    ig_candidates = adapter.fetch_candidates(ig_target, since=reference_time - timedelta(days=30))

    assert len(tt_candidates) == 1
    assert len(ig_candidates) == 1
    assert captured_bodies[0]["profiles"] == ["small_protein_baker"]
    assert captured_bodies[0]["resultsPerPage"] == 15
    assert captured_bodies[0]["shouldDownloadVideos"] is False
    assert captured_bodies[1]["directUrls"] == ["https://www.instagram.com/small_bakery_founder/"]
    assert captured_bodies[1]["resultsType"] == "posts"
    assert captured_bodies[1]["resultsLimit"] == 15
