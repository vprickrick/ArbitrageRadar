"""Abstract 2-pass scraper adapter contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from src.models.domain import CreatorProfileSnapshot, Platform, RawCandidateVideo, WatchTarget


class ScraperAdapter(ABC):
    """Provider-agnostic interface isolating scraping providers from scoring and storage."""

    @abstractmethod
    def fetch_candidates(
        self,
        target: WatchTarget,
        since: datetime,
    ) -> list[RawCandidateVideo]:
        """Pass 1: Lightweight feed/search pull filtered by target and recency cutoff."""

    @abstractmethod
    def fetch_creator_baseline(
        self,
        platform: Platform,
        creator_id: str,
        limit: int = 15,
        creator_handle: str | None = None,
    ) -> CreatorProfileSnapshot:
        """Pass 2: Creator profile and last N post view counts for Pass-1 survivors only."""
