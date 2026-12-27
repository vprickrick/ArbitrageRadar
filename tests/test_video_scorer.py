"""Unit tests for `score_video` covering all gates, ratios, ad-boost, and pool configs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.models.domain import NicheConfig, Platform, RecommendedPlay, VideoStatus
from src.scoring.baseline import compute_creator_baseline
from src.scoring.video_scorer import COMMENTS_ONLY_ENGAGEMENT_FLOOR_RATIO, score_video
from tests.conftest import make_candidate_video, make_creator_profile


def test_burner_account_below_follower_min(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(views=100_000, comments=400, shares=300)
    creator = make_creator_profile(follower_count=250)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is False
    assert "below_follower_min" in score.rejection_reasons
    assert score.status == VideoStatus.NOISE
    assert score.suggested_pool_play is None


def test_huge_creator_above_follower_max(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(views=3_000_000, comments=5_606, shares=186_800)
    creator = make_creator_profile(follower_count=701_900)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is False
    assert "above_follower_max" in score.rejection_reasons
    assert score.status == VideoStatus.NOISE


def test_low_sample_under_5_posts_creator_scored_deterministically(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(views=120_000, comments=500, shares=400)
    creator = make_creator_profile(
        follower_count=4_000,
        recent_views=(1_000, 6_000, 120_000),
    )
    baseline = compute_creator_baseline(creator.recent_views)
    assert baseline.low_sample_baseline is True
    assert baseline.median_recent_views == 6_000

    score = score_video(
        video,
        creator,
        target_niche,
        baseline=baseline,
        reference_time=reference_time,
    )
    # max(followers=4_000, median_recent_views=6_000, 1) == 6_000 -> ratio = 20.0
    assert score.arbitrage_ratio == pytest.approx(20.0)
    assert score.status == VideoStatus.OUTLIER


def test_zero_division_clamping(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(views=0, comments=0, shares=0)
    creator = make_creator_profile(follower_count=0, recent_views=())

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.arbitrage_ratio == 0.0
    assert score.niche_relative_ratio == 0.0
    assert score.engagement_rate == 0.0
    assert score.status == VideoStatus.NOISE


def test_suspected_boosted_ad_via_sponsored_flag(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(
        views=100_000,
        comments=3_000,
        shares=2_000,
        is_sponsored=True,
    )
    creator = make_creator_profile(follower_count=5_000)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is True
    assert score.is_ad_suspect is True
    assert score.ad_suspect_reasons == ("sponsored_flag",)
    assert score.status == VideoStatus.NOISE


def test_suspected_boosted_ad_via_low_engagement_rate(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    # Mirrors boosted ad pattern observed in tiktok_sample.json: 202k views, 3 comments, 14 shares
    video = make_candidate_video(
        views=202_000,
        comments=3,
        shares=14,
        is_sponsored=False,
    )
    creator = make_creator_profile(follower_count=10_400)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is True
    assert score.engagement_rate < target_niche.min_engagement_rate
    assert score.is_ad_suspect is True
    assert score.ad_suspect_reasons == ("low_engagement_rate",)
    assert score.status == VideoStatus.NOISE


def test_clean_outlier_passes_all_gates(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    video = make_candidate_video(views=100_000, comments=400, shares=300)
    creator = make_creator_profile(follower_count=5_000)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is True
    assert score.rejection_reasons == ()
    assert score.is_ad_suspect is False
    assert score.arbitrage_ratio == pytest.approx(20.0)
    assert score.niche_relative_ratio == pytest.approx(100_000 / 15_000)
    assert score.status == VideoStatus.OUTLIER
    assert score.suggested_pool_play == RecommendedPlay.PLAY1_OUTEXECUTE


def test_clean_non_outlier_remains_candidate(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    # Passes min_views (60k >= 50k), follower band (20k in 1k..50k), engagement >= 0.005,
    # but arbitrage_ratio = 60k / 20k = 3.0 < min_arbitrage_ratio (5.0).
    video = make_candidate_video(views=60_000, comments=250, shares=150)
    creator = make_creator_profile(follower_count=20_000)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is True
    assert score.is_ad_suspect is False
    assert score.arbitrage_ratio == pytest.approx(3.0)
    assert score.status == VideoStatus.CANDIDATE
    assert score.suggested_pool_play is None


def test_target_vs_donor_niche_thresholds(
    target_niche: NicheConfig,
    donor_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    # Same 120k-view video by a 12k-follower creator:
    # - Breaks out in the target niche (min_views=50k, min_arbitrage_ratio=5.0)
    # - Fails view floor in the donor niche (min_views=250k)
    mid_video = make_candidate_video(views=120_000, comments=500, shares=400)
    creator = make_creator_profile(follower_count=12_000)

    target_score = score_video(mid_video, creator, target_niche, reference_time=reference_time)
    donor_score = score_video(mid_video, creator, donor_niche, reference_time=reference_time)

    assert target_score.status == VideoStatus.OUTLIER
    assert target_score.niche_relative_ratio == pytest.approx(8.0)
    assert target_score.suggested_pool_play == RecommendedPlay.PLAY1_OUTEXECUTE

    assert donor_score.passed_gates is False
    assert "below_min_views" in donor_score.rejection_reasons
    assert donor_score.niche_relative_ratio == pytest.approx(1.2)
    assert donor_score.status == VideoStatus.NOISE

    # A 300k-view video by the same 12k-follower creator clears the donor pool -> PLAY2_PORT
    mega_video = make_candidate_video(views=300_000, comments=1_200, shares=900)
    donor_hit = score_video(mega_video, creator, donor_niche, reference_time=reference_time)
    assert donor_hit.status == VideoStatus.OUTLIER
    assert donor_hit.suggested_pool_play == RecommendedPlay.PLAY2_PORT


def test_recency_window_rejection(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    stale_time = reference_time - timedelta(days=target_niche.recency_days + 1)
    video = make_candidate_video(views=150_000, posted_at=stale_time)
    creator = make_creator_profile(follower_count=5_000)

    score = score_video(video, creator, target_niche, reference_time=reference_time)
    assert score.passed_gates is False
    assert "outside_recency_window" in score.rejection_reasons
    assert score.status == VideoStatus.NOISE


def test_instagram_missing_shares_uses_calibrated_comments_only_fallback(
    target_niche: NicheConfig,
    reference_time: datetime,
) -> None:
    # target_niche.min_engagement_rate == 0.005 -> comments-only fallback floor = 0.00125
    # Organic Instagram Reel: 100k views, 250 comments (0.25%), shares omitted.
    # Would have been falsely flagged as ad_suspect under the combined 0.5% floor!
    creator = make_creator_profile(
        platform=Platform.INSTAGRAM,
        follower_count=5_000,
    )
    ig_missing_shares = make_candidate_video(
        platform=Platform.INSTAGRAM,
        views=100_000,
        comments=250,
        shares=0,
        shares_available=False,
        raw_url="https://www.instagram.com/reel/org1/",
    )
    score_missing = score_video(
        ig_missing_shares,
        creator,
        target_niche,
        reference_time=reference_time,
    )
    assert score_missing.engagement_rate == pytest.approx(250 / 100_000)
    assert score_missing.engagement_rate >= (
        target_niche.min_engagement_rate * COMMENTS_ONLY_ENGAGEMENT_FLOOR_RATIO
    )
    assert score_missing.is_ad_suspect is False
    assert score_missing.ad_suspect_reasons == ()
    assert score_missing.status == VideoStatus.OUTLIER

    # Passing shares=None directly also syncs shares_available=False and uses fallback
    ig_none_shares = make_candidate_video(
        platform=Platform.INSTAGRAM,
        views=100_000,
        comments=250,
        shares=None,
        shares_available=True,
        raw_url="https://www.instagram.com/reel/org2/",
    )
    assert ig_none_shares.shares_available is False
    score_none = score_video(
        ig_none_shares,
        creator,
        target_niche,
        reference_time=reference_time,
    )
    assert score_none.is_ad_suspect is False
    assert score_none.status == VideoStatus.OUTLIER

    # Boosted Instagram ad with missing shares still gets caught (10 / 200k = 0.00005 < 0.00125)
    ig_boosted_ad = make_candidate_video(
        platform=Platform.INSTAGRAM,
        views=200_000,
        comments=10,
        shares=None,
        raw_url="https://www.instagram.com/reel/ad1/",
    )
    score_ad = score_video(
        ig_boosted_ad,
        creator,
        target_niche,
        reference_time=reference_time,
    )
    assert score_ad.is_ad_suspect is True
    assert score_ad.ad_suspect_reasons == ("low_engagement_rate",)
    assert score_ad.status == VideoStatus.NOISE

    # When shares ARE available (e.g. TikTok or Instagram with explicit sharesCount=0),
    # the full combined min_engagement_rate (0.005) still applies
    ig_explicit_zero_shares = make_candidate_video(
        platform=Platform.INSTAGRAM,
        views=100_000,
        comments=250,
        shares=0,
        shares_available=True,
        raw_url="https://www.instagram.com/reel/zero_shares/",
    )
    score_explicit = score_video(
        ig_explicit_zero_shares,
        creator,
        target_niche,
        reference_time=reference_time,
    )
    assert score_explicit.is_ad_suspect is True
    assert score_explicit.ad_suspect_reasons == ("low_engagement_rate",)
    assert score_explicit.status == VideoStatus.NOISE


def test_scoring_module_is_ast_pure() -> None:
    """Enforce zero network, DB, or filesystem imports inside `src/scoring/`."""
    import ast
    from pathlib import Path

    scoring_dir = Path(__file__).resolve().parents[1] / "src" / "scoring"
    allowed_top_level_imports = {
        "__future__",
        "collections",
        "datetime",
        "math",
        "src",
        "statistics",
        "typing",
    }
    found_imports: set[str] = set()
    for py_file in sorted(scoring_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found_imports.add(node.module.split(".")[0])

    disallowed = sorted(found_imports - allowed_top_level_imports)
    assert disallowed == [], f"Unexpected impure imports in src/scoring/: {disallowed}"
