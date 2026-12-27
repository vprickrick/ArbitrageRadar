"""Unit tests for all 4 `market_stage` states and transitions."""

from __future__ import annotations

from src.models.domain import FormatSnapshotMetrics, MarketStage, NicheConfig
from src.scoring.market_stage import classify_market_stage


def test_unverified_single_creator_regardless_of_views(target_niche: NicheConfig) -> None:
    current = FormatSnapshotMetrics(
        unique_creators_7d=1,
        outlier_videos_7d=3,
        median_views_7d=500_000,
    )
    assert classify_market_stage(current, None, target_niche) == MarketStage.UNVERIFIED


def test_transition_unverified_to_early_arbitrage_1_to_2_creators(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=1,
        outlier_videos_7d=1,
        median_views_7d=100_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=2,
        outlier_videos_7d=2,
        median_views_7d=120_000,
    )
    # 1 -> 2 is +100%, but transitioning out of unverified must enter early_arbitrage.
    assert classify_market_stage(current, prev, target_niche) == MarketStage.EARLY_ARBITRAGE


def test_early_arbitrage_first_snapshot_with_2_plus_creators(
    target_niche: NicheConfig,
) -> None:
    current = FormatSnapshotMetrics(
        unique_creators_7d=3,
        outlier_videos_7d=4,
        median_views_7d=target_niche.min_views,
    )
    assert classify_market_stage(current, None, target_niche) == MarketStage.EARLY_ARBITRAGE


def test_early_arbitrage_moderate_creator_growth(target_niche: NicheConfig) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=4,
        outlier_videos_7d=5,
        median_views_7d=100_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=5,  # +25% (< +50%)
        outlier_videos_7d=6,
        median_views_7d=110_000,
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.EARLY_ARBITRAGE


def test_peaking_sharp_creator_supply_growth_at_exact_50pct_boundary(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=4,
        outlier_videos_7d=5,
        median_views_7d=100_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=6,  # +50% exact boundary
        outlier_videos_7d=9,
        median_views_7d=120_000,
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.PEAKING


def test_saturated_rising_supply_and_falling_views_at_exact_minus_25pct_boundary(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=6,
        outlier_videos_7d=9,
        median_views_7d=100_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=8,  # +33% supply
        outlier_videos_7d=10,
        median_views_7d=75_000,  # -25% exact boundary
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.SATURATED


def test_saturated_elevated_flat_supply_and_falling_views(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=10,
        outlier_videos_7d=14,
        median_views_7d=100_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=10,  # elevated/flat supply (0% change)
        outlier_videos_7d=12,
        median_views_7d=60_000,  # -40% views
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.SATURATED


def test_saturated_takes_precedence_over_peaking_when_views_collapse(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=4,
        outlier_videos_7d=6,
        median_views_7d=200_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=8,  # +100% supply
        outlier_videos_7d=10,
        median_views_7d=100_000,  # -50% views (still >= min_views=50k, but collapsing!)
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.SATURATED


def test_below_min_views_without_saturation_drop_stays_unverified(
    target_niche: NicheConfig,
) -> None:
    prev = FormatSnapshotMetrics(
        unique_creators_7d=3,
        outlier_videos_7d=3,
        median_views_7d=40_000,
    )
    current = FormatSnapshotMetrics(
        unique_creators_7d=3,
        outlier_videos_7d=3,
        median_views_7d=35_000,  # -12.5% drop, below min_views=50k
    )
    assert classify_market_stage(current, prev, target_niche) == MarketStage.UNVERIFIED
