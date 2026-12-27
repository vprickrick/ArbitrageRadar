"""Deterministic 4-stage format market lifecycle classifier."""

from __future__ import annotations

from src.models.domain import FormatSnapshotMetrics, MarketStage, NicheConfig

PEAKING_CREATOR_GROWTH_THRESHOLD = 0.50
SATURATED_VIEWS_DROP_THRESHOLD = -0.25


def classify_market_stage(
    current_snapshot: FormatSnapshotMetrics,
    previous_snapshot: FormatSnapshotMetrics | None,
    niche_config: NicheConfig,
) -> MarketStage:
    """Classify a format's market lifecycle from supply (creators) vs. price (median views).

    Precedence:
    1. `unverified`: `unique_creators_7d < 2` (single-creator breakout is not a market).
    2. When `previous_snapshot` exists and had `unique_creators_7d >= 2`:
       - `saturated`: rising or elevated creator supply (`creator_growth >= 0`) paired with
         falling median views (`<= -25%` vs previous snapshot, requiring `prev.median_views_7d > 0`).
       - `peaking`: `median_views_7d >= niche_config.min_views` with sharp creator supply growth
         (`>= +50%` vs previous snapshot).
       - `early_arbitrage`: `median_views_7d >= niche_config.min_views` with flat/moderate supply growth.
       - `unverified`: views below `niche_config.min_views` without meeting saturation drop criteria.
    3. When `previous_snapshot` is `None` or was `unverified` (`unique_creators_7d < 2`):
       - `early_arbitrage` if `median_views_7d >= niche_config.min_views`, else `unverified`.
       (Prevents a `1 -> 2` creator verification transition from falsely jumping straight to `peaking`.)
    """
    if current_snapshot.unique_creators_7d < 2:
        return MarketStage.UNVERIFIED

    if previous_snapshot is None or previous_snapshot.unique_creators_7d < 2:
        if current_snapshot.median_views_7d >= niche_config.min_views:
            return MarketStage.EARLY_ARBITRAGE
        return MarketStage.UNVERIFIED

    creator_growth = (
        current_snapshot.unique_creators_7d - previous_snapshot.unique_creators_7d
    ) / previous_snapshot.unique_creators_7d

    views_change = (
        (current_snapshot.median_views_7d - previous_snapshot.median_views_7d)
        / previous_snapshot.median_views_7d
        if previous_snapshot.median_views_7d > 0
        else 0.0
    )

    if (
        creator_growth >= 0.0
        and previous_snapshot.median_views_7d > 0
        and views_change <= SATURATED_VIEWS_DROP_THRESHOLD
    ):
        return MarketStage.SATURATED

    if current_snapshot.median_views_7d >= niche_config.min_views:
        if creator_growth >= PEAKING_CREATOR_GROWTH_THRESHOLD:
            return MarketStage.PEAKING
        return MarketStage.EARLY_ARBITRAGE

    return MarketStage.UNVERIFIED
