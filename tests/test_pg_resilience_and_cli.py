"""Unit tests for Postgres resilience, YAML niche seeding, and end-to-end CLI funnel."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest

from src.analyzer.clustering import OpenAICompatibleEmbeddingProvider
from src.analyzer.schemas import FormatAnalysisRequest, FormatAnalysisResult, Hook0To3s
from src.cli import _build_default_clusterer, execute_scan_funnel, main as cli_main
from src.config import Settings
from src.db.connection import (
    MIN_POSTGRES_CONNECT_TIMEOUT_SECONDS,
    connect_postgres,
    is_transient_pg_error,
)
from src.db.repository import InMemoryRepository, PostgresRepository
from src.models.domain import (
    BarrierToEntry,
    MarketStage,
    Platform,
    RecommendedPlay,
)
from src.scrapers.fixture_adapter import FixtureScraperAdapter
from src.seeding import DEFAULT_NICHES_CONFIG_PATH, load_niches_config, seed_niches_from_yaml
from tests.conftest import TEST_FIXTURES_DIR


class _SqlStateError(psycopg.OperationalError):
    def __init__(self, message: str, sqlstate: str) -> None:
        self._sqlstate = sqlstate
        super().__init__(message)

    @property
    def sqlstate(self) -> str:
        return self._sqlstate


def test_connect_postgres_enforces_min_15s_timeout_and_retries_transient_sqlstates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    class _FakeConn:
        pass

    def fake_connect(url: str, **kwargs: Any) -> _FakeConn:
        connect_calls.append({"url": url, **kwargs})
        if len(connect_calls) == 1:
            raise _SqlStateError("admin shutdown", "57P01")
        if len(connect_calls) == 2:
            raise _SqlStateError("connection failure", "08006")
        return _FakeConn()

    monkeypatch.setattr(psycopg, "connect", fake_connect)

    conn = connect_postgres(
        "postgresql://user:pass@host/db",
        connect_timeout=5,  # intentionally below 15s floor
        backoff_base_seconds=0.25,
        sleep_fn=sleeps.append,
    )
    assert isinstance(conn, _FakeConn)
    assert len(connect_calls) == 3
    assert all(
        call["connect_timeout"] >= MIN_POSTGRES_CONNECT_TIMEOUT_SECONDS
        for call in connect_calls
    )
    assert sleeps == [0.25, 0.5]
    assert is_transient_pg_error(_SqlStateError("gone", "08003")) is True
    assert is_transient_pg_error(_SqlStateError("unique violation", "23505")) is False


def test_postgres_repository_retries_transient_errors_and_reconnects() -> None:
    sleeps: list[float] = []
    reconnect_count = {"count": 0}
    execute_attempts = {"count": 0}

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, _sql: str, _params: Any = None) -> None:
            execute_attempts["count"] += 1
            if execute_attempts["count"] == 1:
                raise _SqlStateError("connection does not exist", "08003")

        def fetchone(self) -> tuple[Any, ...]:
            return (1, "tiktok", "c1", "handle1", 4000, 1200, False, None)

    class _FakeConn:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def close(self) -> None:
            self.closed = True

    first_conn = _FakeConn()

    def make_new_conn() -> _FakeConn:
        reconnect_count["count"] += 1
        return _FakeConn()

    repo = PostgresRepository(
        first_conn,
        connection_factory=make_new_conn,
        backoff_base_seconds=0.1,
        sleep_fn=sleeps.append,
    )
    creator = repo.get_creator(Platform.TIKTOK, "c1")
    assert creator is not None
    assert creator.handle == "handle1"
    assert execute_attempts["count"] == 2
    assert reconnect_count["count"] == 1
    assert first_conn.closed is True
    assert sleeps == [0.1]


def test_niches_yaml_loads_and_seeds_idempotently() -> None:
    seed_file = load_niches_config(DEFAULT_NICHES_CONFIG_PATH)
    pool_types = {n.pool_type.value for n in seed_file.niches}
    assert pool_types == {"target", "donor"}
    assert [n.slug for n in seed_file.niches] == [
        "tech-explainers-target",
        "visual-storytelling-donor",
    ]

    repo = InMemoryRepository()
    first = seed_niches_from_yaml(repo, DEFAULT_NICHES_CONFIG_PATH)
    second = seed_niches_from_yaml(repo, DEFAULT_NICHES_CONFIG_PATH)

    assert first.niches_upserted == 2
    assert first.watch_targets_upserted == 8
    assert first.niches_deactivated == 0
    assert first.watch_targets_deactivated == 0
    assert second == first
    assert len(repo.niches) == 2
    assert len(repo.watch_targets) == 8


def test_seed_deactivate_missing_soft_deactivates_stale_niches_and_targets_without_deleting(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    initial_yaml = tmp_path / "initial.yaml"
    initial_yaml.write_text(
        """
niches:
  - slug: kept-target
    name: Kept Target
    pool_type: target
    min_views: 50000
    follower_min: 500
    follower_max: 50000
    niche_median_views: 10000
    recency_days: 14
    min_arbitrage_ratio: 10.0
    min_engagement_rate: 0.0015
    active: true
    watch_targets:
      - platform: tiktok
        target_type: keyword
        query_value: keep me
        active: true
      - platform: instagram
        target_type: hashtag
        query_value: dropme
        active: true
  - slug: legacy-donor
    name: Legacy Donor
    pool_type: donor
    min_views: 200000
    follower_min: 1000
    follower_max: 75000
    niche_median_views: 30000
    recency_days: 14
    min_arbitrage_ratio: 10.0
    min_engagement_rate: 0.0015
    active: true
    watch_targets:
      - platform: tiktok
        target_type: keyword
        query_value: legacy query
        active: true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    updated_yaml = tmp_path / "updated.yaml"
    updated_yaml.write_text(
        """
niches:
  - slug: kept-target
    name: Kept Target
    pool_type: target
    min_views: 50000
    follower_min: 500
    follower_max: 50000
    niche_median_views: 10000
    recency_days: 14
    min_arbitrage_ratio: 10.0
    min_engagement_rate: 0.0015
    active: true
    watch_targets:
      - platform: tiktok
        target_type: keyword
        query_value: keep me
        active: true
  - slug: fresh-donor
    name: Fresh Donor
    pool_type: donor
    min_views: 300000
    follower_min: 1000
    follower_max: 75000
    niche_median_views: 40000
    recency_days: 14
    min_arbitrage_ratio: 12.0
    min_engagement_rate: 0.0015
    active: true
    watch_targets:
      - platform: instagram
        target_type: hashtag
        query_value: freshdonor
        active: true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    repo = InMemoryRepository()
    seed_niches_from_yaml(repo, initial_yaml)

    # Default seed (without --deactivate-missing) leaves legacy niche and removed target active
    default_summary = seed_niches_from_yaml(repo, updated_yaml)
    assert default_summary.niches_deactivated == 0
    assert default_summary.watch_targets_deactivated == 0
    assert repo.get_niche_by_slug("legacy-donor").active is True
    assert len(repo.list_active_niches()) == 3
    assert repo.count_active_watch_targets() == 4

    # CLI `seed --deactivate-missing` sets active=FALSE on missing niches & watch_targets, never deletes
    rc = cli_main(
        ["seed", "--config", str(updated_yaml), "--deactivate-missing"],
        repo=repo,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Deactivated 1 stale niches and 2 stale watch targets." in out

    # Historical rows are preserved (never deleted)
    assert len(repo.niches) == 3
    assert len(repo.watch_targets) == 4
    assert repo.get_niche_by_slug("legacy-donor").active is False
    assert [n.slug for n in repo.list_active_niches()] == ["kept-target", "fresh-donor"]
    assert repo.count_active_watch_targets() == 2

    kept_targets = repo.list_watch_targets(repo.get_niche_by_slug("kept-target").id, active_only=False)
    by_query = {wt.query_value: wt.active for wt in kept_targets}
    assert by_query == {"keep me": True, "dropme": False}

    # Re-running with --deactivate-missing is idempotent (0 additional deactivations)
    repeat_summary = seed_niches_from_yaml(repo, updated_yaml, deactivate_missing=True)
    assert repeat_summary.niches_deactivated == 0
    assert repeat_summary.watch_targets_deactivated == 0


def test_postgres_repository_deactivate_missing_uses_update_never_delete() -> None:
    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[int]]:
            return [(10,), (11,)]

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    pg_repo = PostgresRepository(_FakeConn())
    n_niches = pg_repo.deactivate_niches_not_in(["healthy-desserts-target"])
    n_targets = pg_repo.deactivate_watch_targets_not_in([1, 2, 3])
    assert n_niches == 2
    assert n_targets == 2
    assert len(executed) == 2
    for sql, _ in executed:
        assert "UPDATE" in sql.upper()
        assert "DELETE" not in sql.upper()
        assert "active = false" in sql.lower()


def test_cli_seed_and_scan_funnel_in_fixture_mode_without_and_with_analyze(
    capsys: pytest.CaptureFixture[str],
    reference_time: datetime,
    tmp_path: Path,
) -> None:
    fixture_niches_yaml = tmp_path / "fixture_niches.yaml"
    fixture_niches_yaml.write_text(
        """
niches:
  - slug: ai-automation-target
    name: AI Automation (Target)
    pool_type: target
    min_views: 50000
    follower_min: 1000
    follower_max: 50000
    niche_median_views: 15000
    recency_days: 14
    min_arbitrage_ratio: 5.0
    min_engagement_rate: 0.005
    active: true
    watch_targets:
      - platform: instagram
        target_type: hashtag
        query_value: aiautomation
        active: true
  - slug: viral-entertainment-donor
    name: Viral Entertainment (Donor)
    pool_type: donor
    min_views: 100000
    follower_min: 1000
    follower_max: 200000
    niche_median_views: 50000
    recency_days: 14
    min_arbitrage_ratio: 4.0
    min_engagement_rate: 0.004
    active: true
    watch_targets:
      - platform: tiktok
        target_type: hashtag
        query_value: fyp
        active: true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    repo = InMemoryRepository()

    # 1. Seed subcommand
    rc_seed = cli_main(
        ["seed", "--config", str(fixture_niches_yaml)],
        repo=repo,
    )
    assert rc_seed == 0
    seed_out = capsys.readouterr().out
    assert "Seeded 2 niches" in seed_out

    # 2. Scan subcommand (--mode fixture --no-analyze) with strict caps
    rc_scan = cli_main(
        [
            "scan",
            "--mode",
            "fixture",
            "--niche",
            "viral-entertainment-donor",
            "--max-candidates",
            "20",
            "--max-pass2",
            "5",
            "--no-analyze",
            "--reference-time",
            reference_time.isoformat(),
        ],
        repo=repo,
    )
    assert rc_scan == 0
    scan_out = capsys.readouterr().out
    assert "Scan Funnel [mode=fixture niche=viral-entertainment-donor]:" in scan_out
    assert "pass1_fetched=" in scan_out
    assert "pass1_survivors=" in scan_out
    assert "pass2_fetched=" in scan_out
    assert "outliers_flagged=" in scan_out
    assert "analyzed=0 -> formats_updated=0" in scan_out

    # Confirm Pass-2 creator cap (<= 5) was respected
    assert len(repo.creators) <= 5

    # 3. Scan subcommand with --analyze and mocked LLM on a fresh repo
    analyze_repo = InMemoryRepository()
    seed_niches_from_yaml(analyze_repo, fixture_niches_yaml)

    class _MockLLM:
        def analyze_format(self, _request: FormatAnalysisRequest) -> FormatAnalysisResult:
            return FormatAnalysisResult(
                hook_0_3s=Hook0To3s(
                    visual_pattern_interrupt="Sudden camera zoom into reveal",
                    on_screen_text="Watch till end",
                    opening_spoken_line="",
                ),
                format_archetype="visual reveal loop",
                retention_mechanism="Curiosity gap held until final beat",
                execution_gap_score=7,
                barrier_to_entry=BarrierToEntry.LOW,
                transferability_score=8,
                recommended_play=RecommendedPlay.PLAY2_PORT,
                recommended_play_rationale=(
                    "Strong donor velocity proves universal hook mechanics. "
                    "The visual loop ports cleanly into our AI automation target niche."
                ),
                is_one_off_luck=False,
            )

    fixture_adapter_with_baselines = FixtureScraperAdapter(
        tiktok_fixture_path=None,
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )

    rc_analyze = cli_main(
        [
            "scan",
            "--mode",
            "fixture",
            "--niche",
            "ai-automation-target",
            "--max-candidates",
            "20",
            "--max-pass2",
            "10",
            "--analyze",
            "--reference-time",
            reference_time.isoformat(),
        ],
        repo=analyze_repo,
        adapter=fixture_adapter_with_baselines,
        llm_client=_MockLLM(),
    )
    assert rc_analyze == 0
    analyze_out = capsys.readouterr().out
    assert "pass1_fetched=" in analyze_out
    assert "outliers_flagged=1" in analyze_out
    assert "analyzed=1 -> formats_updated=1" in analyze_out
    assert len(analyze_repo.list_formats()) == 1


def test_cli_wires_embedding_provider_when_configured_and_falls_back_on_error(
    monkeypatch: pytest.MonkeyPatch,
    reference_time: datetime,
    tmp_path: Path,
) -> None:
    import io
    import json
    import urllib.error
    from email.message import Message

    # 1. Settings with LLM_API_KEY + EMBEDDING_MODEL wires OpenAICompatibleEmbeddingProvider
    configured = Settings(
        _env_file=None,
        LLM_API_KEY="gemini-key",
        LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        EMBEDDING_MODEL="gemini-embedding-001",
    )
    clusterer = _build_default_clusterer(configured)
    assert isinstance(clusterer._embedding_provider, OpenAICompatibleEmbeddingProvider)
    assert clusterer._embedding_provider._model == "gemini-embedding-001"
    assert (
        clusterer._embedding_provider._base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    # 2. Missing API key or empty embedding model disables embedding provider cleanly
    no_key = Settings(_env_file=None, LLM_API_KEY="", EMBEDDING_MODEL="gemini-embedding-001")
    assert _build_default_clusterer(no_key)._embedding_provider is None
    no_model = Settings(_env_file=None, LLM_API_KEY="gemini-key", EMBEDDING_MODEL="   ")
    assert _build_default_clusterer(no_model)._embedding_provider is None

    # 3. execute_scan_funnel with llm_client=None uses configured embeddings & falls back cleanly on HTTP 503
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    monkeypatch.setenv("LLM_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")

    fixture_yaml = tmp_path / "emb_niches.yaml"
    fixture_yaml.write_text(
        """
niches:
  - slug: ai-automation-target
    name: AI Automation (Target)
    pool_type: target
    min_views: 50000
    follower_min: 1000
    follower_max: 50000
    niche_median_views: 15000
    recency_days: 14
    min_arbitrage_ratio: 5.0
    min_engagement_rate: 0.005
    active: true
    watch_targets:
      - platform: instagram
        target_type: hashtag
        query_value: aiautomation
        active: true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    repo = InMemoryRepository()
    seed_niches_from_yaml(repo, fixture_yaml)
    # Seed an existing format so FormatClusterer invokes the embedding provider
    repo.create_format(
        slug="spreadsheet-automation-teardown",
        name="spreadsheet automation teardown",
        archetype="spreadsheet automation teardown",
        hook_pattern="Visual: Split screen spreadsheet | Text: 3 prompts",
        barrier_to_entry=BarrierToEntry.LOW,
        market_stage=MarketStage.UNVERIFIED,
        seen_at=reference_time,
    )

    called_urls: list[str] = []
    chat_payload = {
        "hook_0_3s": {
            "visual_pattern_interrupt": "Fast split screen of spreadsheet turning into CRM",
            "on_screen_text": "3 prompts to automate CRM",
            "opening_spoken_line": "Stop updating spreadsheets manually.",
        },
        "format_archetype": "automation teardown spreadsheet",
        "retention_mechanism": "Live before-and-after reveal at the end",
        "execution_gap_score": 8,
        "barrier_to_entry": "low",
        "transferability_score": 7,
        "recommended_play": "play1_outexecute",
        "recommended_play_rationale": (
            "Strong views with basic screen recording show clear demand. "
            "Cleaner motion graphics can out-execute this format."
        ),
        "is_one_off_luck": False,
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeResp:
        called_urls.append(request.full_url)
        if request.full_url.endswith("/embeddings"):
            raise urllib.error.HTTPError(
                request.full_url,
                503,
                "Service Unavailable",
                Message(),
                io.BytesIO(b"embeddings temporarily down"),
            )
        envelope = {
            "choices": [{"message": {"content": f"```json\n{json.dumps(chat_payload)}\n```"}}]
        }
        return _FakeResp(json.dumps(envelope).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=None,
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )
    report, _, analysis_summary = execute_scan_funnel(
        mode="fixture",
        niche_slug="ai-automation-target",
        repo=repo,
        adapter=adapter,
        max_candidates=20,
        max_pass2=10,
        analyze=True,
        reference_time=reference_time,
        llm_client=None,
    )

    assert any(url.endswith("/chat/completions") for url in called_urls)
    assert any(url.endswith("/embeddings") for url in called_urls)
    assert report.analyzed == 1
    assert analysis_summary is not None
    # Matched existing format cleanly via lexical fallback after embeddings 503
    assert analysis_summary.formats_matched == 1
    assert analysis_summary.formats_created == 0
