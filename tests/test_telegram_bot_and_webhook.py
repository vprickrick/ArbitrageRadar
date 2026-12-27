"""Unit tests for Telegram bot authorization, feedback callbacks, /scan lock, and FastAPI webhook."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timezone
from typing import Any

import httpx
import pytest

from src.bot.app import WEBHOOK_SECRET_HEADER, create_app
from src.bot.handlers import BotHandler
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
    ScanRunStatus,
    ScoredVideoRecord,
    TargetType,
    TriggerType,
    VideoAnalysisUpdate,
    VideoStatus,
    WatchTargetSeed,
)
from src.notifications.telegram import TelegramAPIError, TelegramClient


def _make_mock_telegram() -> tuple[TelegramClient, httpx.AsyncClient, list[tuple[str, dict[str, Any]]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        calls.append((method, body))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 300 + len(calls)}})
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": []})
        return httpx.Response(200, json={"ok": True, "result": True})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TelegramClient("123:test-token", client=http_client), http_client, calls


def _seed_video_and_target(
    repo: InMemoryRepository,
    niche: NicheConfig,
    *,
    video_id: str = "vid_bot_1",
    query_value: str = "aiautomation",
    telegram_message_id: int = 700,
) -> tuple[int, int]:
    now = datetime(2026, 12, 23, 9, 0, 0, tzinfo=timezone.utc)
    repo.add_niche(niche)
    wt = repo.upsert_watch_target(
        niche.id,
        WatchTargetSeed(
            platform=Platform.INSTAGRAM,
            target_type=TargetType.HASHTAG,
            query_value=query_value,
            active=True,
        ),
    )
    creator_pk = repo.upsert_creator(
        CreatorProfileSnapshot(
            platform=Platform.INSTAGRAM,
            creator_id="bot_creator_1",
            handle="bot_creator",
            follower_count=10_000,
            recent_views=(3_000, 3_500, 4_000, 4_200, 3_800),
            fetched_at=now,
        ),
        BaselineResult(
            median_recent_views=3_800,
            sample_size=5,
            excluded_outliers=2,
            low_sample_baseline=False,
        ),
    )
    video_pk, _ = repo.upsert_video(
        ScoredVideoRecord(
            platform=Platform.INSTAGRAM,
            video_id=video_id,
            creator_fk=creator_pk,
            niche_id=niche.id,
            watch_target_id=wt.id,
            views=150_000,
            likes=9_000,
            comments=800,
            shares=250,
            posted_at=now,
            raw_url="https://www.instagram.com/reel/bot1/",
            arbitrage_ratio=15.0,
            niche_relative_ratio=7.5,
            is_ad_suspect=False,
            status=VideoStatus.OUTLIER,
        )
    )
    fmt = repo.create_format(
        slug=f"fmt-{video_id}",
        name="Screen Recording Walkthrough",
        archetype="screen recording walkthrough",
        hook_pattern="Zoom on dashboard result",
        barrier_to_entry=BarrierToEntry.LOW,
        market_stage=MarketStage.EARLY_ARBITRAGE,
        seen_at=now,
    )
    repo.upsert_format_snapshot(
        FormatSnapshotRecord(
            format_id=fmt.id,
            niche_id=niche.id,
            snapshot_date=date(2026, 12, 23),
            unique_creators_7d=4,
            outlier_videos_7d=5,
            median_views_7d=165_000,
            market_stage=MarketStage.EARLY_ARBITRAGE,
        )
    )
    repo.save_video_analysis(
        video_pk,
        VideoAnalysisUpdate(
            format_id=fmt.id,
            execution_gap_score=8,
            transferability_score=7,
            recommended_play=RecommendedPlay.PLAY1_OUTEXECUTE,
            status=VideoStatus.ANALYZED,
            is_one_off_luck=False,
            analysis_payload={
                "hook_0_3s": {
                    "visual_pattern_interrupt": "Zoom on dashboard result",
                    "on_screen_text": "Automate this in 5 min",
                    "opening_spoken_line": "Here is the exact flow.",
                },
                "format_archetype": "screen recording walkthrough",
                "retention_mechanism": "Step-by-step workflow reveal",
                "barrier_to_entry": "low",
                "recommended_play_rationale": "Strong arbitrage. Easy to out-execute.",
            },
            analyzed_at=now,
        ),
    )
    repo.mark_video_alerted(video_pk, alerted_at=now, telegram_message_id=telegram_message_id)
    return video_pk, wt.id


def test_unauthorized_user_rejected_on_commands_and_callbacks(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    video_pk, target_id = _seed_video_and_target(repo, target_niche)
    tg, http_client, calls = _make_mock_telegram()

    async def _run() -> None:
        try:
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )

            # Unauthorized /status command
            cmd_res = await bot.handle_update(
                {
                    "update_id": 1,
                    "message": {
                        "message_id": 10,
                        "from": {"id": 999999},
                        "chat": {"id": 999},
                        "text": "/status",
                    },
                }
            )
            assert cmd_res.authorized is False
            assert cmd_res.handled is False

            # Unauthorized /scan command
            scan_res = await bot.handle_update(
                {
                    "update_id": 2,
                    "message": {
                        "message_id": 11,
                        "from": {"id": 999999},
                        "chat": {"id": 999},
                        "text": f"/scan {target_niche.slug} 10",
                    },
                }
            )
            assert scan_res.authorized is False
            assert bot.is_scan_running is False

            # Unauthorized callback_query (Approve / Mute Target)
            cb_res = await bot.handle_update(
                {
                    "update_id": 3,
                    "callback_query": {
                        "id": "cb_unauth_1",
                        "from": {"id": 999999},
                        "data": f"fb:ap:{video_pk}",
                        "message": {"message_id": 700, "chat": {"id": 999}},
                    },
                }
            )
            assert cb_res.authorized is False
            assert cb_res.handled is False

            cb_mute = await bot.handle_update(
                {
                    "update_id": 4,
                    "callback_query": {
                        "id": "cb_unauth_2",
                        "from": {"id": 999999},
                        "data": f"fb:mt:{target_id}",
                        "message": {"message_id": 700, "chat": {"id": 999}},
                    },
                }
            )
            assert cb_mute.authorized is False

            # Zero DB mutations and zero outbound Telegram API calls
            assert calls == []
            assert repo.get_video_by_id(video_pk).status == VideoStatus.ANALYZED  # type: ignore[union-attr]
            assert repo.get_watch_target(target_id).active is True  # type: ignore[union-attr]
            assert repo.feedback_events == []
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_approve_noise_low_signal_warning_and_mute_target_callbacks(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    v1_pk, target_id = _seed_video_and_target(repo, target_niche, video_id="vid_fb_1", telegram_message_id=701)
    v2_pk, _ = _seed_video_and_target(repo, target_niche, video_id="vid_fb_2", telegram_message_id=702)
    tg, http_client, calls = _make_mock_telegram()

    async def _run() -> None:
        try:
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )

            # 1. Approve v1
            res_ap = await bot.handle_update(
                {
                    "update_id": 10,
                    "callback_query": {
                        "id": "cb_ap",
                        "from": {"id": 111111},
                        "data": f"fb:ap:{v1_pk}",
                        "message": {"message_id": 701, "chat": {"id": 999}},
                    },
                }
            )
            assert res_ap.authorized is True
            assert res_ap.action == FeedbackAction.APPROVE.value
            assert repo.get_video_by_id(v1_pk).status == VideoStatus.APPROVED  # type: ignore[union-attr]
            assert repo.get_watch_target(target_id).approved_count == 1  # type: ignore[union-attr]
            assert any(m == "answerCallbackQuery" and p["callback_query_id"] == "cb_ap" for m, p in calls)
            assert any(m == "editMessageReplyMarkup" and p["message_id"] == 701 for m, p in calls)

            # 2. Seed 4 prior noise votes so the next noise click hits 5/6 = 83.3% (>=5 & >=80%)
            now = datetime(2026, 12, 23, 9, 30, 0, tzinfo=timezone.utc)
            for _ in range(4):
                repo.record_feedback_event(
                    video_id=v2_pk,
                    watch_target_id=target_id,
                    telegram_user_id=111111,
                    action=FeedbackAction.NOISE,
                    created_at=now,
                )

            calls.clear()
            res_ns = await bot.handle_update(
                {
                    "update_id": 11,
                    "callback_query": {
                        "id": "cb_ns",
                        "from": {"id": 111111},
                        "data": f"fb:ns:{v2_pk}",
                        "message": {"message_id": 702, "chat": {"id": 999}},
                    },
                }
            )
            assert res_ns.authorized is True
            assert res_ns.action == FeedbackAction.NOISE.value
            assert res_ns.low_signal_warning is True
            assert repo.get_video_by_id(v2_pk).status == VideoStatus.NOISE  # type: ignore[union-attr]
            assert repo.get_watch_target(target_id).noise_count == 5  # type: ignore[union-attr]
            assert any(m == "answerCallbackQuery" and p["callback_query_id"] == "cb_ns" for m, p in calls)
            assert any(m == "editMessageReplyMarkup" and p["message_id"] == 702 for m, p in calls)
            assert any(
                m == "sendMessage" and "Low-signal target alert" in p["text"]
                for m, p in calls
            )

            # 3. Mute Target
            calls.clear()
            res_mt = await bot.handle_update(
                {
                    "update_id": 12,
                    "callback_query": {
                        "id": "cb_mt",
                        "from": {"id": 111111},
                        "data": f"fb:mt:{target_id}",
                        "message": {"message_id": 702, "chat": {"id": 999}},
                    },
                }
            )
            assert res_mt.authorized is True
            assert res_mt.action == FeedbackAction.MUTE_TARGET.value
            muted_target = repo.get_watch_target(target_id)
            assert muted_target is not None and muted_target.active is False
            assert any(m == "answerCallbackQuery" and p["callback_query_id"] == "cb_mt" for m, p in calls)
            assert any(m == "editMessageReplyMarkup" and p["message_id"] == 702 for m, p in calls)
            assert repo.feedback_events[-1].action == FeedbackAction.MUTE_TARGET
            assert repo.feedback_events[-1].video_id == v2_pk
            assert repo.feedback_events[-1].watch_target_id == target_id
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_scan_concurrency_lock_blocks_overlapping_runs(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    repo.add_niche(target_niche)
    tg, http_client, calls = _make_mock_telegram()

    async def _run() -> None:
        gate = asyncio.Event()
        started = asyncio.Event()
        runner_calls: list[tuple[str, int, int]] = []

        async def slow_scan_runner(slug: str, max_c: int, max_p2: int) -> str:
            runner_calls.append((slug, max_c, max_p2))
            started.set()
            await gate.wait()
            return "pass1_fetched=5 -> pass1_survivors=2 -> pass2_fetched=2 -> outliers_flagged=1 -> analyzed=1 -> formats_updated=1"

        try:
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
                scan_runner=slow_scan_runner,
                rate_limit_seconds=0.0,
            )

            first = await bot.handle_update(
                {
                    "update_id": 20,
                    "message": {
                        "message_id": 100,
                        "from": {"id": 111111},
                        "chat": {"id": 999},
                        "text": f"/scan {target_niche.slug} 15",
                    },
                }
            )
            assert first.action == "scan_started"
            assert bot.is_scan_running is True
            await started.wait()

            # Overlapping second /scan MUST be blocked by lock
            second = await bot.handle_update(
                {
                    "update_id": 21,
                    "message": {
                        "message_id": 101,
                        "from": {"id": 111111},
                        "chat": {"id": 999},
                        "text": f"/scan {target_niche.slug} 10",
                    },
                }
            )
            assert second.action == "scan_busy"
            assert len(runner_calls) == 1
            assert any("already running" in p["text"] for m, p in calls if m == "sendMessage")

            # Release first scan and verify lock clears
            gate.set()
            assert bot.active_scan_task is not None
            await bot.active_scan_task
            assert bot.is_scan_running is False
            assert any("Scan complete:" in p["text"] for m, p in calls if m == "sendMessage")
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_formats_and_status_commands(target_niche: NicheConfig) -> None:
    repo = InMemoryRepository()
    _seed_video_and_target(repo, target_niche, video_id="vid_fmt_1")
    now = datetime(2026, 12, 23, 9, 0, 0, tzinfo=timezone.utc)
    run_id = repo.create_scan_run(TriggerType.SCHEDULED, target_niche.id, now)
    repo.finish_scan_run(
        run_id,
        status=ScanRunStatus.COMPLETED,
        items_scraped_pass1=12,
        items_enriched_pass2=4,
        outliers_flagged=2,
        finished_at=now,
    )
    tg, http_client, calls = _make_mock_telegram()

    async def _run() -> None:
        try:
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )

            fmt_res = await bot.handle_update(
                {
                    "update_id": 30,
                    "message": {
                        "message_id": 200,
                        "from": {"id": 111111},
                        "chat": {"id": 999},
                        "text": "/formats early_arbitrage",
                    },
                }
            )
            assert fmt_res.action == "formats"
            fmt_text = calls[-1][1]["text"]
            assert "EARLY_ARBITRAGE" in fmt_text
            assert "Screen Recording Walkthrough" in fmt_text
            assert "creators_7d=4" in fmt_text
            assert "median_views_7d=165.0K" in fmt_text

            status_res = await bot.handle_update(
                {
                    "update_id": 31,
                    "message": {
                        "message_id": 201,
                        "from": {"id": 111111},
                        "chat": {"id": 999},
                        "text": "/status",
                    },
                }
            )
            assert status_res.action == "status"
            status_text = calls[-1][1]["text"]
            assert "Active Niches:" in status_text
            assert "pass1=12 -> pass2=4 -> outliers=2" in status_text
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_fastapi_webhook_secret_verification_and_health(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    video_pk, _ = _seed_video_and_target(repo, target_niche, video_id="vid_wh_1", telegram_message_id=750)
    tg, http_client, calls = _make_mock_telegram()

    async def _run() -> None:
        try:
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )
            app = create_app(bot, webhook_secret="top-secret-token")

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
                # 1. Health check
                health = await api.get("/health")
                assert health.status_code == 200
                assert health.json() == {"status": "ok"}

                payload = {
                    "update_id": 40,
                    "callback_query": {
                        "id": "cb_wh",
                        "from": {"id": 111111},
                        "data": f"fb:ap:{video_pk}",
                        "message": {"message_id": 750, "chat": {"id": 999}},
                    },
                }

                # 2. Missing secret header -> 403
                no_header = await api.post("/webhooks/telegram", json=payload)
                assert no_header.status_code == 403
                assert repo.get_video_by_id(video_pk).status == VideoStatus.ANALYZED  # type: ignore[union-attr]

                # 3. Wrong secret header -> 403
                bad_header = await api.post(
                    "/webhooks/telegram",
                    json=payload,
                    headers={WEBHOOK_SECRET_HEADER: "wrong-secret"},
                )
                assert bad_header.status_code == 403
                assert repo.get_video_by_id(video_pk).status == VideoStatus.ANALYZED  # type: ignore[union-attr]

                # 4. Valid secret header -> 200 and executes Approve feedback
                ok_resp = await api.post(
                    "/webhooks/telegram",
                    json=payload,
                    headers={WEBHOOK_SECRET_HEADER: "top-secret-token"},
                )
                assert ok_resp.status_code == 200
                assert ok_resp.json() == {
                    "ok": True,
                    "handled": True,
                    "authorized": True,
                    "action": "approve",
                }
                assert repo.get_video_by_id(video_pk).status == VideoStatus.APPROVED  # type: ignore[union-attr]
                assert len(calls) == 2  # answerCallbackQuery + editMessageReplyMarkup
        finally:
            await http_client.aclose()

    asyncio.run(_run())


def test_bot_run_polling_advances_offset_and_processes_updates(
    target_niche: NicheConfig,
) -> None:
    repo = InMemoryRepository()
    video_pk, _ = _seed_video_and_target(repo, target_niche, video_id="vid_poll_1", telegram_message_id=760)
    get_updates_offsets: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        if method == "getUpdates":
            get_updates_offsets.append(body.get("offset"))
            if len(get_updates_offsets) == 1:
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "result": [
                            {
                                "update_id": 500,
                                "callback_query": {
                                    "id": "cb_poll",
                                    "from": {"id": 111111},
                                    "data": f"fb:ap:{video_pk}",
                                    "message": {"message_id": 760, "chat": {"id": 999}},
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(200, json={"ok": True, "result": []})
        return httpx.Response(200, json={"ok": True, "result": True})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tg = TelegramClient("123:test-token", client=http_client)
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )
            processed = await bot.run_polling(poll_timeout=1, max_iterations=2)
            assert processed == 1
            assert get_updates_offsets == [None, 501]
            assert repo.get_video_by_id(video_pk).status == VideoStatus.APPROVED  # type: ignore[union-attr]

    asyncio.run(_run())


def test_expired_callback_query_tolerates_400_records_feedback_and_updates_markup(
    target_niche: NicheConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = InMemoryRepository()
    video_pk, target_id = _seed_video_and_target(
        repo,
        target_niche,
        video_id="vid_expired_cb",
        telegram_message_id=770,
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    def expired_handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        calls.append((method, body))
        if method == "answerCallbackQuery":
            return httpx.Response(
                400,
                json={
                    "ok": False,
                    "error_code": 400,
                    "description": (
                        "Bad Request: query is too old and response timeout expired "
                        "or query ID is invalid"
                    ),
                },
            )
        return httpx.Response(200, json={"ok": True, "result": True})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(expired_handler)) as http_client:
            tg = TelegramClient("123:test-token", client=http_client)
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )
            with caplog.at_level(logging.WARNING):
                res = await bot.handle_update(
                    {
                        "update_id": 600,
                        "callback_query": {
                            "id": "cb_stale_1",
                            "from": {"id": 111111},
                            "data": f"fb:ap:{video_pk}",
                            "message": {"message_id": 770, "chat": {"id": 999}},
                        },
                    }
                )

            assert res.handled is True
            assert res.action == FeedbackAction.APPROVE.value
            assert repo.get_video_by_id(video_pk).status == VideoStatus.APPROVED  # type: ignore[union-attr]
            assert repo.get_watch_target(target_id).approved_count == 1  # type: ignore[union-attr]
            assert len(repo.feedback_events) == 1
            assert any(m == "answerCallbackQuery" for m, _ in calls)
            assert any(
                m == "editMessageReplyMarkup" and p["message_id"] == 770
                for m, p in calls
            )
            assert "Ignoring expired/invalid Telegram callback_query_id" in caplog.text

        # Non-expired HTTP 500 from answerCallbackQuery must still raise TelegramAPIError
        def server_err_handler(request: httpx.Request) -> httpx.Response:
            method = request.url.path.rsplit("/", 1)[-1]
            if method == "answerCallbackQuery":
                return httpx.Response(
                    500,
                    json={"ok": False, "error_code": 500, "description": "Internal Server Error"},
                )
            return httpx.Response(200, json={"ok": True, "result": True})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(server_err_handler)
        ) as err_http:
            err_tg = TelegramClient("123:test-token", client=err_http)
            err_bot = BotHandler(
                repo=repo,
                telegram_client=err_tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )
            with pytest.raises(TelegramAPIError):
                await err_bot.handle_update(
                    {
                        "update_id": 601,
                        "callback_query": {
                            "id": "cb_500",
                            "from": {"id": 111111},
                            "data": "fb:noop",
                            "message": {"message_id": 770, "chat": {"id": 999}},
                        },
                    }
                )

    asyncio.run(_run())


def test_run_polling_advances_offset_past_failing_update_and_continues(
    target_niche: NicheConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = InMemoryRepository()
    video_pk, _ = _seed_video_and_target(
        repo,
        target_niche,
        video_id="vid_poll_resilient",
        telegram_message_id=780,
    )
    get_updates_offsets: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8"))
        if method == "getUpdates":
            get_updates_offsets.append(body.get("offset"))
            if len(get_updates_offsets) == 1:
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "result": [
                            {
                                "update_id": 700,
                                "message": {
                                    "message_id": 1,
                                    "from": {"id": 111111},
                                    "chat": {"id": 999},
                                    "text": "/status",
                                },
                            },
                            {
                                "update_id": 701,
                                "callback_query": {
                                    "id": "cb_after_fail",
                                    "from": {"id": 111111},
                                    "data": f"fb:ap:{video_pk}",
                                    "message": {"message_id": 780, "chat": {"id": 999}},
                                },
                            },
                        ],
                    },
                )
            return httpx.Response(200, json={"ok": True, "result": []})
        if method == "sendMessage":
            # Force update 700 (/status) to blow up with an unexpected HTTP 500
            return httpx.Response(
                500,
                json={"ok": False, "error_code": 500, "description": "Transient failure"},
            )
        return httpx.Response(200, json={"ok": True, "result": True})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tg = TelegramClient("123:test-token", client=http_client)
            bot = BotHandler(
                repo=repo,
                telegram_client=tg,
                allowed_user_ids={111111},
                default_chat_id=999,
            )
            with caplog.at_level(logging.ERROR):
                processed = await bot.run_polling(poll_timeout=1, max_iterations=2)

            # Update 700 failed and was logged; update 701 succeeded; offset advanced to 702
            assert processed == 1
            assert get_updates_offsets == [None, 702]
            assert repo.get_video_by_id(video_pk).status == VideoStatus.APPROVED  # type: ignore[union-attr]
            assert "update_id=700" in caplog.text

    asyncio.run(_run())
