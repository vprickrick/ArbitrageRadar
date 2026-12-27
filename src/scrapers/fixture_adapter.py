"""Offline fixture-backed ScraperAdapter for zero-cost Phase 1 ingestion and testing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.models.domain import (
    CreatorProfileSnapshot,
    Platform,
    RawCandidateVideo,
    TargetType,
    WatchTarget,
)
from src.scrapers.base import ScraperAdapter
from src.scrapers.normalizers import normalize_instagram_item, normalize_tiktok_item

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"


class CreatorBaselineNotFoundError(LookupError):
    """Raised when Pass 2 cannot resolve a creator's follower count or baseline."""


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _matches_target(candidate: RawCandidateVideo, target: WatchTarget) -> bool:
    query = target.query_value.strip().lower()
    if target.target_type == TargetType.HASHTAG:
        clean_tag = query.lstrip("#")
        search_in = (candidate.search_input or "").strip().lstrip("#").lower()
        return clean_tag in candidate.hashtags or search_in == clean_tag
    if target.target_type == TargetType.KEYWORD:
        search_in = (candidate.search_input or "").strip().lower()
        return (
            query in candidate.caption.lower()
            or query in candidate.hashtags
            or query == search_in
        )
    if target.target_type == TargetType.SOUND:
        return candidate.sound_id == target.query_value.strip()
    if target.target_type == TargetType.CREATOR:
        clean_handle = query.lstrip("@")
        return (
            candidate.creator_handle.lower() == clean_handle
            or candidate.creator_id == target.query_value.strip()
        )
    return False


class FixtureScraperAdapter(ScraperAdapter):
    """Reads TikTok and Instagram JSON fixtures offline and simulates 2-pass scraping."""

    def __init__(
        self,
        *,
        tiktok_fixture_path: Path | None = DEFAULT_FIXTURES_DIR / "tiktok_sample.json",
        instagram_fixture_path: Path | None = DEFAULT_FIXTURES_DIR / "instagram_sample.json",
        creator_baselines_path: Path | None = None,
        creator_baselines: dict[tuple[Platform, str], CreatorProfileSnapshot] | None = None,
        reference_time: datetime | None = None,
    ) -> None:
        self._reference_time = _ensure_utc(
            reference_time or datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
        )
        self.pass1_calls: int = 0
        self.pass2_calls: int = 0
        self.pass2_creator_ids: list[tuple[Platform, str]] = []
        self.skipped_non_video_count: int = 0
        self.skipped_slideshow_count: int = 0

        self._candidates_by_platform: dict[Platform, list[RawCandidateVideo]] = {
            Platform.TIKTOK: [],
            Platform.INSTAGRAM: [],
            Platform.YOUTUBE_SHORTS: [],
        }
        self._baselines: dict[tuple[Platform, str], CreatorProfileSnapshot] = {}

        if tiktok_fixture_path is not None and tiktok_fixture_path.exists():
            self._load_platform_fixture(Platform.TIKTOK, tiktok_fixture_path)
        if instagram_fixture_path is not None and instagram_fixture_path.exists():
            self._load_platform_fixture(Platform.INSTAGRAM, instagram_fixture_path)
        if creator_baselines_path is not None and creator_baselines_path.exists():
            self._load_creator_baselines(creator_baselines_path)
        if creator_baselines:
            self._baselines.update(creator_baselines)

    def _load_platform_fixture(self, platform: Platform, path: Path) -> None:
        raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        normalized: list[RawCandidateVideo] = []
        for item in raw_items:
            if platform == Platform.TIKTOK:
                candidate = normalize_tiktok_item(item)
                if candidate is None:
                    self.skipped_non_video_count += 1
                    self.skipped_slideshow_count += 1
                else:
                    normalized.append(candidate)
            elif platform == Platform.INSTAGRAM:
                candidate = normalize_instagram_item(item)
                if candidate is None:
                    self.skipped_non_video_count += 1
                else:
                    normalized.append(candidate)
        self._candidates_by_platform[platform] = normalized

    def _load_creator_baselines(self, path: Path) -> None:
        raw_entries: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        for entry in raw_entries:
            profile = CreatorProfileSnapshot.model_validate(entry)
            self._baselines[(profile.platform, profile.creator_id)] = profile

    def fetch_candidates(
        self,
        target: WatchTarget,
        since: datetime,
    ) -> list[RawCandidateVideo]:
        self.pass1_calls += 1
        since_utc = _ensure_utc(since)
        pool = self._candidates_by_platform.get(target.platform, [])
        return [
            candidate
            for candidate in pool
            if candidate.posted_at >= since_utc and _matches_target(candidate, target)
        ]

    def fetch_creator_baseline(
        self,
        platform: Platform,
        creator_id: str,
        limit: int = 15,
        creator_handle: str | None = None,
    ) -> CreatorProfileSnapshot:
        if limit < 1:
            raise ValueError("limit must be >= 1")

        self.pass2_calls += 1
        key = (platform, creator_id)
        self.pass2_creator_ids.append(key)

        explicit = self._baselines.get(key)
        if explicit is not None:
            return CreatorProfileSnapshot(
                platform=explicit.platform,
                creator_id=explicit.creator_id,
                handle=explicit.handle,
                follower_count=explicit.follower_count,
                recent_views=explicit.recent_views[:limit],
                fetched_at=explicit.fetched_at,
            )

        matching_posts = sorted(
            (
                post
                for post in self._candidates_by_platform.get(platform, [])
                if post.creator_id == creator_id
            ),
            key=lambda p: p.posted_at,
            reverse=True,
        )
        if not matching_posts:
            raise CreatorBaselineNotFoundError(
                f"No fixture profile or posts found for ({platform.value}, {creator_id})"
            )

        newest = matching_posts[0]
        if newest.creator_follower_count is None:
            raise CreatorBaselineNotFoundError(
                f"Follower count missing for ({platform.value}, {creator_id}); "
                "provide a creator_baselines fixture for Instagram Pass 2."
            )

        return CreatorProfileSnapshot(
            platform=platform,
            creator_id=creator_id,
            handle=newest.creator_handle,
            follower_count=newest.creator_follower_count,
            recent_views=tuple(post.views for post in matching_posts[:limit]),
            fetched_at=self._reference_time,
        )
