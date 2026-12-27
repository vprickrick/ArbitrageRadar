"""Unit tests for TelegramClient, HTML digest formatting, callback validation, and digest idempotency."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.analyzer.schemas import FormatAnalysisRequest, FormatAnalysisResult, Hook0To3s
from src.cli import main as cli_main
from src.db.repository import InMemoryRepository
from src.models.domain import (
    BarrierToEntry,
    BaselineResult,
    CreatorProfileSnapshot,
    FeedbackAction,
    FormatSnapshotRecord,
    MarketStage,
    NicheConfig,
    Platform,
    RecommendedPlay,
    ScoredVideoRecord,
    TargetType,
    VideoAnalysisUpdate,
    VideoStatus,
    WatchTargetSeed,
)
from src.notifications.telegram import (
    TELEGRAM_CALLBACK_DATA_MAX_BYTES,
    TELEGRAM_MESSAGE_MAX_CHARS,
    TelegramClient,
    build_callback_data,
    build_digest_keyboard,
    dispatch_digest,
    format_digest_card,
    hydrate_digest_candidate,
    parse_callback_data,
    validate_callback_data,
)
from src.scrapers.fixture_adapter import FixtureScraperAdapter
from src.seeding import DEFAULT_NICHES_CONFIG_PATH, seed_niches_from_yaml
from tests.conftest import TEST_FIXTURES_DIR


def _seed_analyzed_video(
    repo: InMemoryRepository,
    niche: NicheConfig,
    *,
    video_id: str = "vid_100",
    creator_id: str = "creator_100",
    handle: str = "small_creator",
    hook_visual: str = "Split-screen before/after reveal",
    hook_text: str = "I replaced 4 tools with 1 workflow",
    hook_spoken: str = "Stop paying for four SaaS tools.",
    archetype: str = "tool consolidation teardown",
    retention: str = "Step-by-step payoff revealed at second 24",
    rationale: str = (
        "Low production polish with 14x arbitrage ratio proves high demand. "
        "Re-shooting with crisp B-roll can capture the underserved target niche."
    ),
    raw_url: str = "https://www.instagram.com/reel/abc123/",
    with_target: bool = True,
    analyzed_at: datetime | None = None,
) -> tuple[int, int | None]:
    now = analyzed_at or datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
    repo.add_niche(niche)
    target_id: int | None = None
    if with_target:
        wt = repo.upsert_watch_target(
            niche.id,
            WatchTargetSeed(
                platform=Platform.INSTAGRAM,
                target_type=TargetType.HASHTAG,
                query_value="aiautomation",
                active=True,
            ),
        )
        target_id = wt.id

    creator_pk = repo.upsert_creator(
        CreatorProfileSnapshot(
            platform=Platform.INSTAGRAM,
            creator_id=creator_id,
            handle=handle,
            follower_count=12_500,
            recent_views=(4_000, 5_000, 4_500, 6_000, 5_200),
            fetched_at=now,
        ),
        BaselineResult(
            median_recent_views=5_000,
            sample_size=5,
            excluded_outliers=2,
            low_sample_baseline=False,
        ),
    )

    fmt = repo.create_format(
        slug=f"fmt-{video_id}",
        name="Tool Consolidation Teardown",
        archetype=archetype,
        hook_pattern=hook_visual,
        barrier_to_entry=BarrierToEntry.LOW,
        market_stage=MarketStage.EARLY_ARBITRAGE,
        seen_at=now,
    )
    repo.upsert_format_snapshot(
        FormatSnapshotRecord(
            format_id=fmt.id,
            niche_id=niche.id,
            snapshot_date=date(2026, 12, 23),
            unique_creators_7d=3,
            outlier_videos_7d=4,
            median_views_7d=180_000,
            market_stage=MarketStage.EARLY_ARBITRAGE,
        )
    )

    video_pk, _ = repo.upsert_video(
        ScoredVideoRecord(
            platform=Platform.INSTAGRAM,
            video_id=video_id,
            creator_fk=creator_pk,
            niche_id=niche.id,
            watch_target_id=target_id,
            format_id=None,
            views=185_000,
            likes=14_000,
            comments=950,
            shares=420,
            posted_at=now,
            raw_url=raw_url,
            arbitrage_ratio=14.8,
            niche_relative_ratio=9.25,
            is_ad_suspect=False,
            status=VideoStatus.OUTLIER,
        )
    )

    repo.save_video_analysis(
        video_pk,
        VideoAnalysisUpdate(
            format_id=fmt.id,
            execution_gap_score=8,
            transferability_score=9,
            recommended_play=RecommendedPlay.PLAY1_OUTEXECUTE,
            status=VideoStatus.ANALYZED,
            is_one_off_luck=False,
            analysis_payload={
                "hook_0_3s": {
                    "visual_pattern_interrupt": hook_visual,
                    "on_screen_text": hook_text,
                    "opening_spoken_line": hook_spoken,
                },
                "format_archetype": archetype,
                "retention_mechanism": retention,
                "barrier_to_entry": "low",
                "recommended_play_rationale": rationale,
            },
            analyzed_at=now,
        ),
    )
    return video_pk, target_id


def test_digest_card_html_escapes_untrusted_text_and_enforces_4096_cap(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    xss_hook = '<script>alert("pwn")</script> & <b>injected</b> "quotes"'
    huge_text = ("A&B <img src=x onerror=1> " * 400).strip()

    video_pk, _ = _seed_analyzed_video(
        repo,
        target_niche,
        handle='evil<handle>&"1"',
        hook_visual=xss_hook,
        hook_text=huge_text,
        hook_spoken=huge_text,
        archetype="<script>archetype</script> " + ("x" * 2000),
        retention=huge_text,
        rationale=huge_text,
        raw_url='https://example.com/v?a=1&b="2"<tag>',
    )
    video = repo.get_video_by_id(video_pk)
    assert video is not None
    candidate = hydrate_digest_candidate(repo, video)

    card = format_digest_card(candidate)
    assert len(card) < TELEGRAM_MESSAGE_MAX_CHARS
    assert "<script>" not in card
    assert "<img " not in card
    assert "&lt;script&gt;" in card
    assert "Play #1 Out-Execute" in card
    assert "EARLY ARBITRAGE" in card
    assert "14.8x" in card
    assert "8/10" in card
    assert "9/10" in card


def test_callback_data_enforces_64_byte_utf8_limit_and_strict_parsing() -> None:
    ap = build_callback_data(FeedbackAction.APPROVE, 42)
    ns = build_callback_data(FeedbackAction.NOISE, 42)
    mt = build_callback_data(FeedbackAction.MUTE_TARGET, 7)
    assert ap == "fb:ap:42"
    assert ns == "fb:ns:42"
    assert mt == "fb:mt:7"

    parsed_ap = parse_callback_data(ap)
    assert parsed_ap.action == FeedbackAction.APPROVE
    assert parsed_ap.entity_id == 42

    parsed_mt = parse_callback_data(mt)
    assert parsed_mt.action == FeedbackAction.MUTE_TARGET
    assert parsed_mt.entity_id == 7

    keyboard = build_digest_keyboard(42, watch_target_id=7)
    buttons = [btn for row in keyboard["inline_keyboard"] for btn in row]
    assert [b["callback_data"] for b in buttons] == ["fb:ap:42", "fb:ns:42", "fb:mt:7"]
    assert all(len(b["callback_data"].encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES for b in buttons)

    # Without watch_target_id, Mute Target button is omitted
    no_target_kb = build_digest_keyboard(42, watch_target_id=None)
    no_target_buttons = [btn for row in no_target_kb["inline_keyboard"] for btn in row]
    assert [b["callback_data"] for b in no_target_buttons] == ["fb:ap:42", "fb:ns:42"]

    # Exceeding 64 UTF-8 bytes must fail loudly (including multi-byte UTF-8)
    with pytest.raises(ValueError, match="64 UTF-8 bytes"):
        validate_callback_data("a" * 65)
    with pytest.raises(ValueError, match="64 UTF-8 bytes"):
        validate_callback_data("\U0001f680" * 17)  # 17 * 4 = 68 bytes
    with pytest.raises(ValueError, match="64 UTF-8 bytes"):
        build_callback_data(FeedbackAction.APPROVE, int("9" * 60))
    with pytest.raises(ValueError):
        parse_callback_data("fb:unknown:12")
    with pytest.raises(ValueError):
        parse_callback_data("fb:ap:notanint")


def test_telegram_client_methods_and_set_webhook_allowed_updates() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        recorded.append((method, body))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 901}})
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": [{"update_id": 10}]})
        return httpx.Response(200, json={"ok": True, "result": True})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = TelegramClient("123:test-token", client=http_client)
            sent = await client.send_message(999, "<b>Hello</b>")
            assert sent["message_id"] == 901

            assert await client.set_webhook(
                "https://bot.example.com/webhooks/telegram",
                secret_token="super-secret",
            )
            updates = await client.get_updates(offset=10, timeout=5)
            assert updates == [{"update_id": 10}]
            await client.answer_callback_query("cb-1", text="OK")
            await client.edit_message_reply_markup(999, 901, reply_markup={"inline_keyboard": []})

    asyncio.run(_run())

    methods = [m for m, _ in recorded]
    assert methods == [
        "sendMessage",
        "setWebhook",
        "getUpdates",
        "answerCallbackQuery",
        "editMessageReplyMarkup",
    ]
    webhook_payload = recorded[1][1]
    assert webhook_payload["allowed_updates"] == ["message", "callback_query"]
    assert webhook_payload["secret_token"] == "super-secret"
    get_updates_payload = recorded[2][1]
    assert get_updates_payload["allowed_updates"] == ["message", "callback_query"]


def test_digest_delivery_is_idempotent_rate_limited_and_marks_only_on_success(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    v1_pk, _ = _seed_analyzed_video(repo, target_niche, video_id="vid_1", creator_id="c1")
    v2_pk, _ = _seed_analyzed_video(repo, target_niche, video_id="vid_2", creator_id="c2")

    sent_payloads: list[dict[str, Any]] = []
    sleeps: list[float] = []
    next_msg_id = {"value": 500}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        next_msg_id["value"] += 1
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": next_msg_id["value"]}},
        )

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = TelegramClient("123:test-token", client=http_client)
            first = await dispatch_digest(
                repo,
                client,
                chat_id=777,
                limit=10,
                rate_limit_seconds=1.1,
                sleep_fn=fake_sleep,
            )
            assert first.attempted == 2
            assert first.sent == 2
            assert first.failed == 0
            assert set(first.video_ids_sent) == {v1_pk, v2_pk}
            # Spacing applied between cards (2 cards => 1 sleep of 1.1s)
            assert sleeps == [1.1]

            v1 = repo.get_video_by_id(v1_pk)
            v2 = repo.get_video_by_id(v2_pk)
            assert v1 is not None and v1.alerted_at is not None and v1.telegram_message_id == 501
            assert v2 is not None and v2.alerted_at is not None and v2.telegram_message_id == 502

            # Second digest call MUST send 0 duplicate alerts
            second = await dispatch_digest(
                repo,
                client,
                chat_id=777,
                limit=10,
                rate_limit_seconds=1.1,
                sleep_fn=fake_sleep,
            )
            assert second.attempted == 0
            assert second.sent == 0
            assert len(sent_payloads) == 2

    asyncio.run(_run())


def test_digest_does_not_mark_alerted_when_telegram_send_fails(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    v1_pk, _ = _seed_analyzed_video(repo, target_niche, video_id="vid_fail", creator_id="cf")

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"ok": False, "description": "Telegram outage"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as http_client:
            client = TelegramClient("123:test-token", client=http_client)
            summary = await dispatch_digest(
                repo,
                client,
                chat_id=777,
                limit=10,
                rate_limit_seconds=0.0,
            )
            assert summary.attempted == 1
            assert summary.sent == 0
            assert summary.failed == 1
            v1 = repo.get_video_by_id(v1_pk)
            assert v1 is not None
            assert v1.alerted_at is None
            assert v1.telegram_message_id is None

    asyncio.run(_run())


def test_cli_run_scheduled_and_digest_subcommands_in_fixture_mode(
    capsys: pytest.CaptureFixture[str],
    reference_time: datetime,
    tmp_path: Path,
) -> None:
    fixture_niches_yaml = tmp_path / "scheduled_niches.yaml"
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
  - slug: paused-donor
    name: Paused Donor
    pool_type: donor
    min_views: 100000
    follower_min: 1000
    follower_max: 200000
    niche_median_views: 50000
    recency_days: 14
    min_arbitrage_ratio: 4.0
    min_engagement_rate: 0.004
    active: false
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
    seed_niches_from_yaml(repo, fixture_niches_yaml)

    class _MockLLM:
        def analyze_format(self, _request: FormatAnalysisRequest) -> FormatAnalysisResult:
            return FormatAnalysisResult(
                hook_0_3s=Hook0To3s(
                    visual_pattern_interrupt="Fast split-screen reveal",
                    on_screen_text="1 workflow beats 4 tools",
                    opening_spoken_line="Watch this automation.",
                ),
                format_archetype="workflow consolidation teardown",
                retention_mechanism="Final result withheld until last beat",
                execution_gap_score=8,
                barrier_to_entry=BarrierToEntry.LOW,
                transferability_score=8,
                recommended_play=RecommendedPlay.PLAY1_OUTEXECUTE,
                recommended_play_rationale=(
                    "Small creator achieved high arbitrage ratio with basic editing. "
                    "Higher-polish execution can capture target demand quickly."
                ),
                is_one_off_luck=False,
            )

    sent_messages: list[dict[str, Any]] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        sent_messages.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 800 + len(sent_messages)}})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(tg_handler))
    tg_client = TelegramClient("123:test-token", client=http_client)

    adapter = FixtureScraperAdapter(
        tiktok_fixture_path=None,
        instagram_fixture_path=TEST_FIXTURES_DIR / "instagram_reels_sample.json",
        creator_baselines_path=TEST_FIXTURES_DIR / "creator_baselines.json",
        reference_time=reference_time,
    )

    try:
        rc = cli_main(
            [
                "run-scheduled",
                "--mode",
                "fixture",
                "--max-candidates",
                "20",
                "--max-pass2",
                "10",
                "--rate-limit-seconds",
                "0",
                "--reference-time",
                reference_time.isoformat(),
            ],
            repo=repo,
            adapter=adapter,
            llm_client=_MockLLM(),
            telegram_client=tg_client,
            chat_id=12345,
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "Scheduled Funnel [mode=fixture niche=ai-automation-target]:" in out
        assert "paused-donor" not in out
        assert "Digest summary: attempted=1 sent=1 failed=0" in out
        assert len(sent_messages) == 1

        # Re-running standalone `digest` must send 0 duplicates
        rc_digest = cli_main(
            ["digest", "--limit", "10", "--rate-limit-seconds", "0"],
            repo=repo,
            telegram_client=tg_client,
            chat_id=12345,
        )
        assert rc_digest == 0
        digest_out = capsys.readouterr().out
        assert "Digest summary: attempted=0 sent=0 failed=0" in digest_out
        assert len(sent_messages) == 1
    finally:
        asyncio.run(http_client.aclose())
