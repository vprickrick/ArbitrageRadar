"""Live async Apify v2 2-pass ScraperAdapter with strict budget guardrails and retries."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import httpx

from src.config import get_settings
from src.db.repository import Repository
from src.models.domain import (
    CreatorProfileSnapshot,
    Platform,
    RawCandidateVideo,
    TargetType,
    WatchTarget,
)
from src.scrapers.base import ScraperAdapter
from src.scrapers.normalizers import (
    PayloadNormalizationError,
    normalize_instagram_item,
    normalize_tiktok_item,
)

logger = logging.getLogger(__name__)

APIFY_BASE_URL = "https://api.apify.com/v2"
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
AUTH_ERROR_HTTP_STATUSES = frozenset({401, 403})


class ApifyScraperError(RuntimeError):
    """Raised when an Apify REST API call fails or returns malformed data."""


class ApifyAuthError(ApifyScraperError):
    """Raised immediately (no retries) on missing credentials or HTTP 401/403."""


class Pass2BudgetExceededError(ApifyScraperError):
    """Raised when live Pass-2 creator enrichment reaches `max_creators_pass2`."""


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _run_async(coro: Awaitable[Any]) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _sanitize_profile_identifier(raw: str | None) -> str:
    """Normalize a username/handle or ID to a bare profile identifier (no `@` or URL prefix)."""
    if not raw:
        return ""
    value = raw.strip()
    lower = value.lower()
    for marker in ("tiktok.com/@", "tiktok.com/", "instagram.com/"):
        idx = lower.find(marker)
        if idx != -1:
            value = value[idx + len(marker) :]
            break
    value = value.split("?", 1)[0].split("#", 1)[0].split("/", 1)[0]
    return value.strip().lstrip("@").strip()


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
        return parsed if parsed >= 0 else None
    except ValueError:
        return None


_INSTAGRAM_NON_VIDEO_TYPES = frozenset({"image", "sidecar", "carousel", "photo"})


def _valid_non_negative_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _extract_instagram_post_views(post: dict[str, Any]) -> int | None:
    """Extract video views (`videoPlayCount` -> `videoViewCount`), excluding static posts."""
    post_type = str(post.get("type") or "").strip().lower()
    if post_type in _INSTAGRAM_NON_VIDEO_TYPES:
        return None

    play_count = _valid_non_negative_int(post.get("videoPlayCount"))
    view_count = _valid_non_negative_int(post.get("videoViewCount"))
    if play_count is not None and (play_count > 0 or view_count is None):
        return play_count
    if view_count is not None:
        return view_count

    for fallback_key in ("playCount", "viewCount"):
        val = _valid_non_negative_int(post.get(fallback_key))
        if val is not None:
            return val
    return None


def _extract_instagram_views_from_posts(
    posts: list[Any],
    *,
    limit: int,
) -> list[int]:
    """Extract deduplicated, newest-first recent Reels/video view counts from Instagram posts."""
    scored: list[tuple[str, int]] = []
    seen_ids: set[str] = set()
    for idx, post in enumerate(posts):
        if not isinstance(post, dict):
            continue
        post_key = str(post.get("id") or post.get("shortCode") or f"idx-{idx}")
        if post_key in seen_ids:
            continue
        views = _extract_instagram_post_views(post)
        if views is None:
            continue
        seen_ids.add(post_key)
        ts = str(post.get("timestamp") or "")
        scored.append((ts, views))

    # Sort newest first when ISO timestamps are present, preserving original order on ties
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [views for _, views in scored[:limit]]


class ApifyScraperAdapter(ScraperAdapter):
    """Live 2-pass Apify REST adapter using async `httpx` with hard budget guardrails."""

    def __init__(
        self,
        *,
        api_token: str | None = None,
        tiktok_actor: str | None = None,
        instagram_actor: str | None = None,
        base_url: str = APIFY_BASE_URL,
        max_candidates: int = 20,
        max_creators_pass2: int = 10,
        creator_cache_hours: int | None = None,
        repo: Repository | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if max_creators_pass2 < 0:
            raise ValueError("max_creators_pass2 must be >= 0")

        settings = get_settings()
        self._api_token = api_token if api_token is not None else settings.apify_api_token
        self._tiktok_actor = tiktok_actor or settings.apify_tiktok_actor
        self._instagram_actor = instagram_actor or settings.apify_instagram_actor
        self._base_url = base_url.rstrip("/")
        self._max_candidates = max_candidates
        self._max_creators_pass2 = max_creators_pass2
        self._creator_cache_hours = (
            creator_cache_hours
            if creator_cache_hours is not None
            else settings.creator_cache_hours
        )
        self._repo = repo
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn or (lambda: datetime.now(timezone.utc))

        # Tracks handles seen in Pass 1 so Pass 2 can query creator profiles cleanly
        self._known_handles: dict[tuple[Platform, str], str] = {}

        # Runtime budget/diagnostic counters
        self.pass1_calls: int = 0
        self.pass2_live_calls: int = 0
        self.pass2_cache_hits: int = 0
        self.skipped_non_video_count: int = 0
        self.skipped_slideshow_count: int = 0
        self.skipped_stale_count: int = 0

    @property
    def max_candidates(self) -> int:
        return self._max_candidates

    @property
    def max_creators_pass2(self) -> int:
        return self._max_creators_pass2

    def _actor_id_for_platform(self, platform: Platform) -> str:
        if platform == Platform.TIKTOK:
            return self._tiktok_actor
        if platform == Platform.INSTAGRAM:
            return self._instagram_actor
        raise ApifyScraperError(f"No Apify actor configured for platform {platform.value!r}")

    def _build_pass1_input(
        self,
        target: WatchTarget,
        *,
        max_candidates: int,
    ) -> dict[str, Any]:
        query = target.query_value.strip()
        if target.platform == Platform.TIKTOK:
            if target.target_type == TargetType.HASHTAG:
                return {
                    "hashtags": [query.lstrip("#")],
                    "resultsPerPage": max_candidates,
                    "shouldDownloadVideos": False,
                    "shouldDownloadSubtitles": True,
                }
            if target.target_type == TargetType.CREATOR:
                handle = _sanitize_profile_identifier(query) or query.lstrip("@")
                return {
                    "profiles": [handle],
                    "resultsPerPage": max_candidates,
                    "shouldDownloadVideos": False,
                    "shouldDownloadSubtitles": True,
                }
            return {
                "searchQueries": [query],
                "resultsPerPage": max_candidates,
                "shouldDownloadVideos": False,
                "shouldDownloadSubtitles": True,
            }

        if target.platform == Platform.INSTAGRAM:
            if target.target_type == TargetType.HASHTAG:
                tag = query.lstrip("#")
                return {
                    "directUrls": [f"https://www.instagram.com/explore/tags/{tag}/"],
                    "resultsType": "posts",
                    "resultsLimit": max_candidates,
                }
            if target.target_type == TargetType.CREATOR:
                handle = _sanitize_profile_identifier(query) or query.lstrip("@")
                return {
                    "directUrls": [f"https://www.instagram.com/{handle}/"],
                    "resultsType": "posts",
                    "resultsLimit": max_candidates,
                }
            return {
                "search": query,
                "searchType": "hashtag",
                "resultsType": "posts",
                "resultsLimit": max_candidates,
            }

        raise ApifyScraperError(f"Unsupported platform for Pass 1: {target.platform.value!r}")

    def _resolve_pass2_profile(
        self,
        platform: Platform,
        creator_id: str,
        creator_handle: str | None = None,
    ) -> str:
        """Resolve bare username/handle for Pass-2 lookup, falling back to bare `creator_id`."""
        explicit = _sanitize_profile_identifier(creator_handle)
        if explicit:
            self._known_handles[(platform, creator_id)] = explicit
            return explicit
        known = _sanitize_profile_identifier(self._known_handles.get((platform, creator_id)))
        if known:
            return known
        fallback = _sanitize_profile_identifier(creator_id)
        return fallback or creator_id.strip()

    def _build_pass2_input(
        self,
        platform: Platform,
        creator_id: str,
        *,
        limit: int,
        creator_handle: str | None = None,
    ) -> dict[str, Any]:
        profile_identifier = self._resolve_pass2_profile(
            platform,
            creator_id,
            creator_handle=creator_handle,
        )
        if platform == Platform.TIKTOK:
            return {
                "profiles": [profile_identifier],
                "resultsPerPage": limit,
                "shouldDownloadVideos": False,
                "shouldDownloadSubtitles": False,
            }
        if platform == Platform.INSTAGRAM:
            return {
                "directUrls": [f"https://www.instagram.com/{profile_identifier}/"],
                "resultsType": "details",
                "resultsLimit": min(max(limit, 1), 15),
            }
        raise ApifyScraperError(f"Unsupported platform for Pass 2: {platform.value!r}")

    def _build_instagram_reels_baseline_input(
        self,
        handle: str,
        *,
        limit: int,
    ) -> dict[str, Any]:
        clean_handle = handle.lstrip("@")
        capped_limit = min(max(limit, 1), 15)
        return {
            "directUrls": [f"https://www.instagram.com/{clean_handle}/reels/"],
            "resultsType": "posts",
            "resultsLimit": capped_limit,
        }

    async def _post_actor_sync_items(
        self,
        actor_id: str,
        actor_input: dict[str, Any],
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if not self._api_token:
            raise ApifyAuthError(
                "APIFY_API_TOKEN is not configured; set APIFY_API_TOKEN in .env or pass api_token."
            )

        encoded_actor = quote(actor_id, safe="~-_.")
        url = f"{self._base_url}/actors/{encoded_actor}/run-sync-get-dataset-items"
        params: dict[str, Any] = {"clean": "true"}
        if limit is not None:
            params["limit"] = str(limit)

        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        async with httpx.AsyncClient(
            timeout=self._timeout_seconds,
            transport=self._transport,
        ) as client:
            attempt = 0
            while True:
                try:
                    response = await client.post(
                        url,
                        params=params,
                        headers=headers,
                        json=actor_input,
                    )
                except httpx.TransportError as exc:
                    if attempt >= self._max_retries:
                        raise ApifyScraperError(
                            f"Apify transport failure after {attempt + 1} attempts: {exc}"
                        ) from exc
                    delay = self._backoff_base_seconds * (2**attempt)
                    attempt += 1
                    logger.warning(
                        "Apify transport error (%s); retrying %d/%d in %.2fs",
                        exc,
                        attempt,
                        self._max_retries,
                        delay,
                    )
                    await self._sleep_fn(delay)
                    continue

                if response.status_code in AUTH_ERROR_HTTP_STATUSES:
                    raise ApifyAuthError(
                        f"Apify authentication/authorization failed (HTTP {response.status_code}): "
                        f"{response.text[:300]}"
                    )

                if response.status_code in RETRYABLE_HTTP_STATUSES:
                    if attempt >= self._max_retries:
                        raise ApifyScraperError(
                            f"Apify returned HTTP {response.status_code} after "
                            f"{attempt + 1} attempts: {response.text[:300]}"
                        )
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    delay = (
                        retry_after
                        if retry_after is not None
                        else self._backoff_base_seconds * (2**attempt)
                    )
                    attempt += 1
                    logger.warning(
                        "Apify HTTP %d for actor %s; retrying %d/%d in %.2fs",
                        response.status_code,
                        actor_id,
                        attempt,
                        self._max_retries,
                        delay,
                    )
                    await self._sleep_fn(delay)
                    continue

                if response.status_code < 200 or response.status_code >= 300:
                    raise ApifyScraperError(
                        f"Apify actor {actor_id} failed with HTTP {response.status_code}: "
                        f"{response.text[:300]}"
                    )

                try:
                    data = response.json()
                except ValueError as exc:
                    raise ApifyScraperError(
                        f"Apify actor {actor_id} returned non-JSON body: {exc}"
                    ) from exc

                if not isinstance(data, list):
                    raise ApifyScraperError(
                        f"Expected JSON list of dataset items from Apify, got {type(data).__name__}"
                    )
                return data

    async def fetch_candidates_async(
        self,
        target: WatchTarget,
        since: datetime,
        *,
        max_candidates: int | None = None,
    ) -> list[RawCandidateVideo]:
        """Pass 1 (async): pull up to `max_candidates` items and normalize to strict schemas."""
        cap = max_candidates if max_candidates is not None else self._max_candidates
        if cap < 1:
            raise ValueError("max_candidates must be >= 1")

        self.pass1_calls += 1
        since_utc = _ensure_utc(since)
        actor_id = self._actor_id_for_platform(target.platform)
        actor_input = self._build_pass1_input(target, max_candidates=cap)
        raw_items = await self._post_actor_sync_items(actor_id, actor_input, limit=cap)

        candidates: list[RawCandidateVideo] = []
        for item in raw_items:
            if len(candidates) >= cap:
                break
            if target.platform == Platform.TIKTOK:
                candidate = normalize_tiktok_item(item)
                if candidate is None:
                    self.skipped_non_video_count += 1
                    self.skipped_slideshow_count += 1
                    continue
            elif target.platform == Platform.INSTAGRAM:
                candidate = normalize_instagram_item(item)
                if candidate is None:
                    self.skipped_non_video_count += 1
                    continue
            else:
                raise ApifyScraperError(f"Unsupported platform {target.platform.value!r}")

            self._known_handles[(candidate.platform, candidate.creator_id)] = (
                candidate.creator_handle
            )
            if candidate.posted_at >= since_utc:
                candidates.append(candidate)
            else:
                self.skipped_stale_count += 1

        return candidates

    def _check_cached_creator(
        self,
        platform: Platform,
        creator_id: str,
    ) -> CreatorProfileSnapshot | None:
        if self._repo is None or self._creator_cache_hours <= 0:
            return None
        cached = self._repo.get_creator(platform, creator_id)
        if cached is None or cached.last_checked_at is None:
            return None
        if cached.median_recent_views is None:
            return None
        cutoff = _ensure_utc(self._clock_fn()) - timedelta(hours=self._creator_cache_hours)
        if cached.last_checked_at < cutoff:
            return None
        self.pass2_cache_hits += 1
        return CreatorProfileSnapshot(
            platform=cached.platform,
            creator_id=cached.creator_id,
            handle=cached.handle,
            follower_count=cached.follower_count,
            recent_views=(cached.median_recent_views,),
            fetched_at=cached.last_checked_at,
        )

    async def fetch_creator_baseline_async(
        self,
        platform: Platform,
        creator_id: str,
        limit: int = 15,
        creator_handle: str | None = None,
    ) -> CreatorProfileSnapshot:
        """Pass 2 (async): fetch creator profile + 10–15 recent posts with cache & budget cap."""
        if limit < 1:
            raise ValueError("limit must be >= 1")

        cached_snapshot = self._check_cached_creator(platform, creator_id)
        if cached_snapshot is not None:
            return cached_snapshot

        if self.pass2_live_calls >= self._max_creators_pass2:
            raise Pass2BudgetExceededError(
                f"Pass-2 live creator budget exceeded ({self._max_creators_pass2} creators)"
            )

        self.pass2_live_calls += 1
        actor_id = self._actor_id_for_platform(platform)
        actor_input = self._build_pass2_input(
            platform,
            creator_id,
            limit=limit,
            creator_handle=creator_handle,
        )
        raw_items = await self._post_actor_sync_items(actor_id, actor_input, limit=limit)

        if not raw_items:
            profile_label = self._resolve_pass2_profile(
                platform,
                creator_id,
                creator_handle=creator_handle,
            )
            raise ApifyScraperError(
                f"Apify Pass 2 returned no items for ({platform.value}, {creator_id}, profile={profile_label})"
            )

        now_utc = _ensure_utc(self._clock_fn())

        if platform == Platform.TIKTOK:
            posts: list[RawCandidateVideo] = []
            for item in raw_items:
                candidate = normalize_tiktok_item(item)
                if candidate is None:
                    self.skipped_non_video_count += 1
                    self.skipped_slideshow_count += 1
                    continue
                posts.append(candidate)
            posts.sort(key=lambda p: p.posted_at, reverse=True)
            if not posts:
                raise ApifyScraperError(
                    f"Apify Pass 2 returned only non-video/slideshow items for ({platform.value}, {creator_id})"
                )
            newest = posts[0]
            if newest.creator_follower_count is None:
                raise PayloadNormalizationError(
                    f"TikTok Pass 2 missing follower count for creator {creator_id}"
                )
            return CreatorProfileSnapshot(
                platform=Platform.TIKTOK,
                creator_id=newest.creator_id,
                handle=newest.creator_handle,
                follower_count=newest.creator_follower_count,
                recent_views=tuple(p.views for p in posts[:limit]),
                fetched_at=now_utc,
            )

        if platform == Platform.INSTAGRAM:
            capped_limit = min(max(limit, 1), 15)
            first = raw_items[0]
            # Format A: apify~instagram-scraper profile `details` payload
            if isinstance(first, dict) and (
                "followersCount" in first
                or "latestPosts" in first
                or "latestIgtvVideos" in first
            ):
                followers = first.get("followersCount")
                if not isinstance(followers, int) or isinstance(followers, bool) or followers < 0:
                    raise PayloadNormalizationError(
                        f"Instagram profile payload missing valid followersCount for {creator_id}"
                    )
                resolved_id = str(first.get("id") or creator_id)
                handle = str(
                    first.get("username")
                    or self._known_handles.get((platform, creator_id), creator_id)
                )
                embedded_posts: list[Any] = []
                for field_name in ("latestPosts", "latestIgtvVideos"):
                    val = first.get(field_name)
                    if isinstance(val, list):
                        embedded_posts.extend(val)

                recent_views = _extract_instagram_views_from_posts(
                    embedded_posts,
                    limit=capped_limit,
                )

                # Only issue a tightly capped Reels posts call when profile `details` had no video views
                if not recent_views:
                    reels_input = self._build_instagram_reels_baseline_input(
                        handle,
                        limit=capped_limit,
                    )
                    try:
                        reels_items = await self._post_actor_sync_items(
                            actor_id,
                            reels_input,
                            limit=capped_limit,
                        )
                        recent_views = _extract_instagram_views_from_posts(
                            reels_items,
                            limit=capped_limit,
                        )
                    except ApifyAuthError:
                        raise
                    except ApifyScraperError as exc:
                        logger.warning(
                            "Instagram Pass-2 Reels fallback failed for @%s (%s); keeping empty baseline",
                            handle,
                            exc,
                        )

                return CreatorProfileSnapshot(
                    platform=Platform.INSTAGRAM,
                    creator_id=resolved_id,
                    handle=handle,
                    follower_count=followers,
                    recent_views=tuple(recent_views),
                    fetched_at=now_utc,
                )

            # Format B: list of Instagram video items carrying ownerFollowersCount
            posts = [
                c
                for c in (normalize_instagram_item(item) for item in raw_items)
                if c is not None
            ]
            followers_raw = (
                first.get("ownerFollowersCount") or first.get("followersCount")
                if isinstance(first, dict)
                else None
            )
            if not posts or not isinstance(followers_raw, int) or followers_raw < 0:
                raise PayloadNormalizationError(
                    f"Instagram Pass 2 payload missing profile followersCount for {creator_id}"
                )
            posts.sort(key=lambda p: p.posted_at, reverse=True)
            return CreatorProfileSnapshot(
                platform=Platform.INSTAGRAM,
                creator_id=posts[0].creator_id,
                handle=posts[0].creator_handle,
                follower_count=followers_raw,
                recent_views=tuple(p.views for p in posts[:limit]),
                fetched_at=now_utc,
            )

        raise ApifyScraperError(f"Unsupported platform for Pass 2: {platform.value!r}")

    def fetch_candidates(
        self,
        target: WatchTarget,
        since: datetime,
    ) -> list[RawCandidateVideo]:
        return _run_async(self.fetch_candidates_async(target, since))

    def fetch_creator_baseline(
        self,
        platform: Platform,
        creator_id: str,
        limit: int = 15,
        creator_handle: str | None = None,
    ) -> CreatorProfileSnapshot:
        return _run_async(
            self.fetch_creator_baseline_async(
                platform,
                creator_id,
                limit=limit,
                creator_handle=creator_handle,
            )
        )
