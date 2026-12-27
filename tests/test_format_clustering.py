"""Unit tests for format clustering (normalized taxonomy + embeddings)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging

import pytest

from src.analyzer.clustering import (
    EmbeddingProviderError,
    FormatClusterer,
    normalize_archetype_slug,
)
from src.analyzer.schemas import FormatAnalysisResult, Hook0To3s
from src.db.repository import InMemoryRepository
from src.models.domain import BarrierToEntry, MarketStage, RecommendedPlay


def _make_analysis(
    *,
    archetype: str,
    visual: str = "Fast jump cut to split screen",
    on_screen_text: str = "$10 vs $1000",
    spoken: str = "Can you spot the expensive one?",
    barrier: BarrierToEntry = BarrierToEntry.LOW,
) -> FormatAnalysisResult:
    return FormatAnalysisResult(
        hook_0_3s=Hook0To3s(
            visual_pattern_interrupt=visual,
            on_screen_text=on_screen_text,
            opening_spoken_line=spoken,
        ),
        format_archetype=archetype,
        retention_mechanism="Curiosity gap until final reveal",
        execution_gap_score=8,
        barrier_to_entry=barrier,
        transferability_score=8,
        recommended_play=RecommendedPlay.PLAY1_OUTEXECUTE,
        recommended_play_rationale=(
            "The structure reliably drives high completion rates. "
            "Better production polish will out-execute existing creators."
        ),
        is_one_off_luck=False,
    )


def test_normalized_slug_clusters_case_punctuation_and_plural_variants(
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    clusterer = FormatClusterer()

    first = _make_analysis(archetype="Price-Tier Comparison Challenge")
    match1 = clusterer.match_or_create(first, repo, seen_at=reference_time)
    assert match1.created is True
    assert match1.match_strategy == "created_new"
    assert match1.format_record.slug == "price-tier-comparison-challenge"

    later = reference_time + timedelta(hours=6)
    second = _make_analysis(archetype="price tier comparison challenges!")
    match2 = clusterer.match_or_create(second, repo, seen_at=later)

    assert match2.created is False
    assert match2.match_strategy == "exact_slug"
    assert match2.similarity_score == 1.0
    assert match2.format_record.id == match1.format_record.id
    assert match2.format_record.last_seen_at == later
    assert len(repo.list_formats()) == 1


def test_taxonomy_lexical_similarity_clusters_paraphrased_archetype_and_hook(
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    clusterer = FormatClusterer()

    first = _make_analysis(
        archetype="3-question street trivia",
        visual="Sudden mic thrust to pedestrian",
        on_screen_text="Win $100 for 3 questions",
        spoken="Answer 3 trivia questions for $100",
    )
    match1 = clusterer.match_or_create(first, repo, seen_at=reference_time)
    assert match1.created is True

    second = _make_analysis(
        archetype="street trivia 3-question quiz",
        visual="Rapid mic thrust to pedestrian",
        on_screen_text="$100 for 3 questions",
        spoken="Name 3 trivia answers for $100",
    )
    match2 = clusterer.match_or_create(
        second,
        repo,
        seen_at=reference_time + timedelta(hours=2),
    )

    assert match2.created is False
    assert match2.match_strategy == "taxonomy_lexical"
    assert match2.format_record.id == match1.format_record.id
    assert len(repo.list_formats()) == 1


def test_distinct_archetypes_do_not_falsely_merge_even_with_similar_hooks(
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    clusterer = FormatClusterer()

    shared_hook = dict(
        visual="Split-screen zoom in",
        on_screen_text="Wait until the end",
        spoken="Watch what happens next",
    )
    first = _make_analysis(archetype="POV process breakdown", **shared_hook)
    second = _make_analysis(archetype="price-tier comparison challenge", **shared_hook)

    match1 = clusterer.match_or_create(first, repo, seen_at=reference_time)
    match2 = clusterer.match_or_create(second, repo, seen_at=reference_time)

    assert match1.created is True
    assert match2.created is True
    assert match1.format_record.id != match2.format_record.id
    assert len(repo.list_formats()) == 2


def test_embedding_provider_clusters_semantically_equivalent_wordings(
    reference_time: datetime,
) -> None:
    class _FakeEmbedder:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def embed(self, text: str) -> tuple[float, ...]:
            self.calls.append(text)
            lower = text.lower()
            if "comparison" in lower or "blind taste" in lower:
                return (0.98, 0.15, 0.0)
            return (0.0, 0.1, 0.99)

    repo = InMemoryRepository()
    embedder = _FakeEmbedder()
    clusterer = FormatClusterer(embedding_provider=embedder, embedding_threshold=0.85)

    first = _make_analysis(archetype="price-tier comparison challenge")
    m1 = clusterer.match_or_create(first, repo, seen_at=reference_time)
    assert m1.created is True

    # Completely different lexical tokens, but high embedding cosine similarity
    second = _make_analysis(
        archetype="budget vs luxury blind taste test",
        visual="Blindfolded guest sampling two cups",
        on_screen_text="Cheap vs Expensive",
        spoken="Which cup is the luxury brand?",
    )
    m2 = clusterer.match_or_create(second, repo, seen_at=reference_time)
    assert m2.created is False
    assert m2.match_strategy == "embedding"
    assert m2.similarity_score >= 0.85
    assert m2.format_record.id == m1.format_record.id

    # Orthogonal embedding vector creates a brand-new format
    third = _make_analysis(archetype="silent desk build timelapse")
    m3 = clusterer.match_or_create(third, repo, seen_at=reference_time)
    assert m3.created is True
    assert m3.format_record.id != m1.format_record.id
    assert len(repo.list_formats()) == 2


def test_matching_existing_unknown_barrier_format_refines_barrier(
    reference_time: datetime,
) -> None:
    repo = InMemoryRepository()
    existing = repo.create_format(
        slug=normalize_archetype_slug("POV process breakdown"),
        name="POV process breakdown",
        archetype="POV process breakdown",
        hook_pattern=None,
        barrier_to_entry=BarrierToEntry.UNKNOWN,
        market_stage=MarketStage.UNVERIFIED,
        seen_at=reference_time - timedelta(days=2),
    )

    clusterer = FormatClusterer()
    analysis = _make_analysis(
        archetype="POV process breakdown",
        barrier=BarrierToEntry.MEDIUM,
    )
    match = clusterer.match_or_create(analysis, repo, seen_at=reference_time)

    assert match.created is False
    assert match.format_record.id == existing.id
    assert match.format_record.barrier_to_entry == BarrierToEntry.MEDIUM
    assert match.format_record.last_seen_at == reference_time


def test_embedding_failure_gracefully_falls_back_to_lexical_clustering(
    reference_time: datetime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FailingEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, _text: str) -> tuple[float, ...]:
            self.calls += 1
            raise EmbeddingProviderError("HTTP 503 upstream embeddings unavailable")

    repo = InMemoryRepository()
    embedder = _FailingEmbedder()
    clusterer = FormatClusterer(embedding_provider=embedder)

    first = _make_analysis(
        archetype="3-question street trivia",
        visual="Sudden mic thrust to pedestrian",
        on_screen_text="Win $100 for 3 questions",
        spoken="Answer 3 trivia questions for $100",
    )
    m1 = clusterer.match_or_create(first, repo, seen_at=reference_time)
    assert m1.created is True

    second = _make_analysis(
        archetype="street trivia 3-question quiz",
        visual="Rapid mic thrust to pedestrian",
        on_screen_text="$100 for 3 questions",
        spoken="Name 3 trivia answers for $100",
    )
    with caplog.at_level(logging.WARNING):
        m2 = clusterer.match_or_create(
            second,
            repo,
            seen_at=reference_time + timedelta(hours=1),
        )

    assert embedder.calls == 1
    assert m2.created is False
    assert m2.match_strategy == "taxonomy_lexical"
    assert m2.format_record.id == m1.format_record.id
    assert "falling back to lexical format clustering" in caplog.text
