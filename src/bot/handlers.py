"""Authorized Telegram command & callback handlers with concurrency-locked /scan."""

from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from src.db.repository import Repository
from src.models.domain import (
    FeedbackAction,
    FormatLeaderboardEntry,
    FormatSnapshotRecord,
    MarketStage,
    PoolType,
    StrictDomainModel,
    VideoStatus,
)
from src.notifications.telegram import (
    DEFAULT_ALLOWED_UPDATES,
    DEFAULT_RATE_LIMIT_SECONDS,
    TELEGRAM_SAFE_MAX_CHARS,
    TelegramAPIError,
    TelegramClient,
    build_callback_data,
    build_feedback_recorded_keyboard,
    dispatch_digest,
    parse_callback_data,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_SCAN_CANDIDATES = 20
HARD_MAX_SCAN_CANDIDATES = 100
LOW_SIGNAL_NOISE_MIN_COUNT = 5
LOW_SIGNAL_NOISE_MIN_RATIO = 0.80


class BotDispatchResult(StrictDomainModel):
    """Structured outcome returned by `BotHandler.handle_update`."""

    handled: bool
    authorized: bool
    action: str
    detail: str = ""
    low_signal_warning: bool = False


ScanRunnerFn = Callable[[str, int, int], Awaitable[str]]


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _format_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def _extract_command(text: str) -> tuple[str, list[str]]:
    tokens = text.strip().split()
    if not tokens:
        return "", []
    head = tokens[0]
    if "@" in head:
        head = head.split("@", 1)[0]
    return head.lower(), tokens[1:]


def _is_expired_callback_error(exc: TelegramAPIError) -> bool:
    """Return True when Telegram rejects an expired or stale callback_query_id with HTTP 400."""
    if exc.status_code != 400 and exc.error_code != 400:
        return False
    detail = f"{exc.description} {exc}".lower()
    return (
        "query is too old" in detail
        or "query id is invalid" in detail
        or "response timeout expired" in detail
    )


class BotHandler:
    """Routes Telegram commands and inline feedback callbacks with strict user allow-listing."""

    def __init__(
        self,
        *,
        repo: Repository,
        telegram_client: TelegramClient,
        allowed_user_ids: frozenset[int] | set[int],
        default_chat_id: int | str | None = None,
        scan_runner: ScanRunnerFn | None = None,
        max_pass2: int = 10,
        digest_limit: int = 10,
        rate_limit_seconds: float = DEFAULT_RATE_LIMIT_SECONDS,
        commit_fn: Callable[[], None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._repo = repo
        self._telegram = telegram_client
        self._allowed_user_ids = frozenset(int(uid) for uid in allowed_user_ids)
        self._default_chat_id = default_chat_id
        self._scan_runner = scan_runner
        self._max_pass2 = max_pass2
        self._digest_limit = digest_limit
        self._rate_limit_seconds = rate_limit_seconds
        self._commit_fn = commit_fn
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

        self._scan_lock = asyncio.Lock()
        self._active_scan_niche: str | None = None
        self._active_scan_task: asyncio.Task[None] | None = None

    @property
    def is_scan_running(self) -> bool:
        return self._scan_lock.locked()

    @property
    def active_scan_task(self) -> asyncio.Task[None] | None:
        return self._active_scan_task

    def is_authorized(self, user_id: int | None) -> bool:
        """Fail-closed authorization check against `TELEGRAM_ALLOWED_USER_IDS`."""
        return user_id is not None and user_id in self._allowed_user_ids

    def _maybe_commit(self) -> None:
        if self._commit_fn is not None:
            self._commit_fn()

    async def _safe_answer_callback_query(
        self,
        callback_id: str,
        *,
        text: str | None = None,
        show_alert: bool = False,
    ) -> None:
        """Answer a callback query, tolerating HTTP 400 expired/invalid query IDs."""
        try:
            await self._telegram.answer_callback_query(
                callback_id,
                text=text,
                show_alert=show_alert,
            )
        except TelegramAPIError as exc:
            if _is_expired_callback_error(exc):
                logger.warning(
                    "Ignoring expired/invalid Telegram callback_query_id=%r: %s",
                    callback_id,
                    exc,
                )
                return
            raise

    async def handle_update(self, update: dict[str, Any]) -> BotDispatchResult:
        """Dispatch a raw Telegram Update JSON dict (`message` or `callback_query`)."""
        if not isinstance(update, dict):
            return BotDispatchResult(
                handled=False,
                authorized=False,
                action="ignored",
                detail="Non-dict update payload",
            )

        if "callback_query" in update and isinstance(update["callback_query"], dict):
            return await self.handle_callback_query(update["callback_query"])

        if "message" in update and isinstance(update["message"], dict):
            return await self.handle_message(update["message"])

        return BotDispatchResult(
            handled=False,
            authorized=True,
            action="ignored",
            detail="Unsupported update type",
        )

    async def handle_message(self, message: dict[str, Any]) -> BotDispatchResult:
        """Authorize and process slash commands (`/scan`, `/formats`, `/status`)."""
        sender = message.get("from")
        user_id = sender.get("id") if isinstance(sender, dict) else None
        if not isinstance(user_id, int) or not self.is_authorized(user_id):
            logger.warning("Rejected unauthorized Telegram command from user_id=%r", user_id)
            return BotDispatchResult(
                handled=False,
                authorized=False,
                action="unauthorized",
                detail="User ID not in TELEGRAM_ALLOWED_USER_IDS",
            )

        text = message.get("text")
        chat = message.get("chat")
        chat_id = chat.get("id") if isinstance(chat, dict) else self._default_chat_id
        if not isinstance(text, str) or not text.strip().startswith("/") or chat_id is None:
            return BotDispatchResult(
                handled=False,
                authorized=True,
                action="ignored",
                detail="Not a slash command",
            )

        command, args = _extract_command(text)
        if command == "/scan":
            return await self._handle_scan_command(chat_id, args)
        if command == "/formats":
            return await self._handle_formats_command(chat_id, args)
        if command == "/status":
            return await self._handle_status_command(chat_id)

        await self._telegram.send_message(
            chat_id,
            (
                "Unknown command. Available commands:\n"
                "<code>/scan &lt;niche_slug&gt; [max_candidates]</code>\n"
                "<code>/formats [stage]</code>\n"
                "<code>/status</code>"
            ),
        )
        return BotDispatchResult(
            handled=True,
            authorized=True,
            action="unknown_command",
            detail=command,
        )

    async def _handle_scan_command(
        self,
        chat_id: int | str,
        args: list[str],
    ) -> BotDispatchResult:
        if not args:
            active_slugs = ", ".join(n.slug for n in self._repo.list_active_niches()) or "none"
            await self._telegram.send_message(
                chat_id,
                (
                    "Usage: <code>/scan &lt;niche_slug&gt; [max_candidates]</code>\n"
                    f"Active niches: <code>{_esc(active_slugs)}</code>"
                ),
            )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="scan_usage",
            )

        niche_slug = args[0].strip()
        max_candidates = DEFAULT_MAX_SCAN_CANDIDATES
        if len(args) >= 2:
            try:
                max_candidates = int(args[1])
            except ValueError:
                await self._telegram.send_message(
                    chat_id,
                    "Invalid <code>max_candidates</code>; expected an integer between 1 and 100.",
                )
                return BotDispatchResult(
                    handled=True,
                    authorized=True,
                    action="scan_invalid_args",
                )
            if not (1 <= max_candidates <= HARD_MAX_SCAN_CANDIDATES):
                await self._telegram.send_message(
                    chat_id,
                    f"<code>max_candidates</code> must be between 1 and {HARD_MAX_SCAN_CANDIDATES}.",
                )
                return BotDispatchResult(
                    handled=True,
                    authorized=True,
                    action="scan_invalid_args",
                )

        try:
            niche = self._repo.get_niche_by_slug(niche_slug)
        except KeyError:
            active_slugs = ", ".join(n.slug for n in self._repo.list_active_niches()) or "none"
            await self._telegram.send_message(
                chat_id,
                (
                    f"Niche <code>{_esc(niche_slug)}</code> not found.\n"
                    f"Active niches: <code>{_esc(active_slugs)}</code>"
                ),
            )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="scan_niche_not_found",
                detail=niche_slug,
            )

        if self._scan_lock.locked():
            running_label = self._active_scan_niche or "another niche"
            await self._telegram.send_message(
                chat_id,
                (
                    f"A scan is already running (<code>{_esc(running_label)}</code>). "
                    "Wait for it to finish before starting another scan."
                ),
            )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="scan_busy",
                detail=running_label,
            )

        # Acquire lock before returning so back-to-back /scan calls cannot overlap.
        await self._scan_lock.acquire()
        self._active_scan_niche = niche.slug
        self._active_scan_task = asyncio.create_task(
            self._execute_background_scan(chat_id, niche.slug, max_candidates)
        )
        await self._telegram.send_message(
            chat_id,
            (
                f"Started capped scan for <b>{_esc(niche.slug)}</b> "
                f"(max_candidates={max_candidates}, max_pass2={self._max_pass2})."
            ),
        )
        return BotDispatchResult(
            handled=True,
            authorized=True,
            action="scan_started",
            detail=f"{niche.slug}:{max_candidates}",
        )

    async def _execute_background_scan(
        self,
        chat_id: int | str,
        niche_slug: str,
        max_candidates: int,
    ) -> None:
        try:
            if self._scan_runner is None:
                raise RuntimeError("No scan_runner configured for BotHandler")
            funnel_summary = await self._scan_runner(
                niche_slug,
                max_candidates,
                self._max_pass2,
            )
            digest_summary = await dispatch_digest(
                self._repo,
                self._telegram,
                chat_id=chat_id,
                limit=self._digest_limit,
                rate_limit_seconds=self._rate_limit_seconds,
                now_fn=self._now_fn,
            )
            self._maybe_commit()
            await self._telegram.send_message(
                chat_id,
                (
                    f"<b>Scan complete:</b> <code>{_esc(niche_slug)}</code>\n"
                    f"<code>{_esc(funnel_summary)}</code>\n"
                    f"Digest delivered: {digest_summary.sent}/{digest_summary.attempted}"
                ),
            )
        except Exception as exc:
            logger.exception("Background /scan failed for niche=%s", niche_slug)
            try:
                await self._telegram.send_message(
                    chat_id,
                    f"<b>Scan failed</b> for <code>{_esc(niche_slug)}</code>: {_esc(str(exc)[:300])}",
                )
            except Exception:
                logger.exception("Failed to send /scan failure notice")
        finally:
            self._active_scan_niche = None
            if self._scan_lock.locked():
                self._scan_lock.release()

    def _build_format_entries(self) -> list[FormatLeaderboardEntry]:
        formats = self._repo.list_formats()
        niches_by_id = {n.id: n for n in self._repo.list_active_niches()}
        entries: list[FormatLeaderboardEntry] = []

        for fmt in formats:
            snapshots = self._repo.list_latest_format_snapshots(fmt.id)
            chosen: FormatSnapshotRecord | None = None
            if snapshots:
                target_snaps = [
                    s
                    for s in snapshots
                    if (niche := niches_by_id.get(s.niche_id)) is not None
                    and niche.pool_type == PoolType.TARGET
                ]
                pool_snaps = target_snaps or snapshots
                chosen = max(
                    pool_snaps,
                    key=lambda s: (s.median_views_7d, s.unique_creators_7d, s.snapshot_date),
                )
            entries.append(
                FormatLeaderboardEntry(
                    format_record=fmt,
                    unique_creators_7d=chosen.unique_creators_7d if chosen else 0,
                    outlier_videos_7d=chosen.outlier_videos_7d if chosen else 0,
                    median_views_7d=chosen.median_views_7d if chosen else 0,
                    market_stage=chosen.market_stage if chosen else fmt.market_stage,
                )
            )
        return entries

    async def _handle_formats_command(
        self,
        chat_id: int | str,
        args: list[str],
    ) -> BotDispatchResult:
        requested_stage: MarketStage | None = None
        if args:
            raw_stage = args[0].strip().lower()
            try:
                requested_stage = MarketStage(raw_stage)
            except ValueError:
                valid = ", ".join(stage.value for stage in MarketStage)
                await self._telegram.send_message(
                    chat_id,
                    f"Unknown stage <code>{_esc(raw_stage)}</code>. Valid stages: <code>{valid}</code>",
                )
                return BotDispatchResult(
                    handled=True,
                    authorized=True,
                    action="formats_invalid_stage",
                    detail=raw_stage,
                )

        stage_order = (
            (requested_stage,)
            if requested_stage is not None
            else (
                MarketStage.EARLY_ARBITRAGE,
                MarketStage.PEAKING,
                MarketStage.SATURATED,
            )
        )
        entries = self._build_format_entries()
        lines: list[str] = ["<b>Active Formats by Market Stage</b>"]
        total_shown = 0

        for stage in stage_order:
            group = [e for e in entries if e.market_stage == stage]
            group.sort(
                key=lambda e: (
                    -e.median_views_7d,
                    -e.unique_creators_7d,
                    e.format_record.id,
                )
            )
            if not group:
                continue
            lines.append(f"\n<b>[{stage.value.upper()}]</b>")
            for entry in group[:10]:
                total_shown += 1
                lines.append(
                    f"- {_esc(entry.format_record.name)} | "
                    f"creators_7d={entry.unique_creators_7d} | "
                    f"median_views_7d={_format_count(entry.median_views_7d)}"
                )

        if total_shown == 0:
            lines.append("\nNo formats found for the requested market stage(s) yet.")

        body = "\n".join(lines)
        if len(body) > TELEGRAM_SAFE_MAX_CHARS:
            body = body[: TELEGRAM_SAFE_MAX_CHARS - 3].rstrip() + "..."
        await self._telegram.send_message(chat_id, body)
        return BotDispatchResult(
            handled=True,
            authorized=True,
            action="formats",
            detail=requested_stage.value if requested_stage else "all_active",
        )

    async def _handle_status_command(self, chat_id: int | str) -> BotDispatchResult:
        recent_runs = self._repo.list_recent_scan_runs(limit=3)
        pending_outliers = self._repo.count_pending_outliers()
        unalerted = len(self._repo.list_unalerted_analyzed_videos(limit=1000))
        active_niches = self._repo.list_active_niches()
        active_targets = self._repo.count_active_watch_targets()

        target_niches = sum(1 for n in active_niches if n.pool_type == PoolType.TARGET)
        donor_niches = sum(1 for n in active_niches if n.pool_type == PoolType.DONOR)

        lines = [
            "<b>Engine Status</b>",
            (
                f"Active Niches: <b>{len(active_niches)}</b> "
                f"(target={target_niches}, donor={donor_niches}) | "
                f"Active Targets: <b>{active_targets}</b>"
            ),
            (
                f"Pending Outliers: <b>{pending_outliers}</b> | "
                f"Un-alerted Analyzed: <b>{unalerted}</b>"
            ),
            (
                f"Active Manual Scan: <b>{_esc(self._active_scan_niche)}</b>"
                if self.is_scan_running and self._active_scan_niche
                else "Active Manual Scan: <b>idle</b>"
            ),
        ]

        if recent_runs:
            lines.append("\n<b>Recent Scan Runs</b>")
            for run in recent_runs:
                lines.append(
                    f"- #{run.id} [{run.trigger_type.value}/{run.status.value}] "
                    f"pass1={run.items_scraped_pass1} -> "
                    f"pass2={run.items_enriched_pass2} -> "
                    f"outliers={run.outliers_flagged}"
                )
        else:
            lines.append("\nNo scan runs recorded yet.")

        await self._telegram.send_message(chat_id, "\n".join(lines))
        return BotDispatchResult(
            handled=True,
            authorized=True,
            action="status",
        )

    async def handle_callback_query(
        self,
        callback_query: dict[str, Any],
    ) -> BotDispatchResult:
        """Authorize and process inline button feedback (`Approve`, `Noise`, `Mute Target`)."""
        sender = callback_query.get("from")
        user_id = sender.get("id") if isinstance(sender, dict) else None
        if not isinstance(user_id, int) or not self.is_authorized(user_id):
            logger.warning(
                "Rejected unauthorized Telegram callback_query from user_id=%r",
                user_id,
            )
            return BotDispatchResult(
                handled=False,
                authorized=False,
                action="unauthorized",
                detail="User ID not in TELEGRAM_ALLOWED_USER_IDS",
            )

        callback_id = str(callback_query.get("id") or "")
        raw_data = str(callback_query.get("data") or "")
        message = callback_query.get("message")
        chat_id = (
            message.get("chat", {}).get("id")
            if isinstance(message, dict) and isinstance(message.get("chat"), dict)
            else self._default_chat_id
        )
        message_id = (
            message.get("message_id")
            if isinstance(message, dict) and isinstance(message.get("message_id"), int)
            else None
        )

        try:
            parsed = parse_callback_data(raw_data)
        except ValueError:
            await self._safe_answer_callback_query(
                callback_id,
                text="Invalid feedback payload.",
            )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="invalid_callback",
                detail=raw_data,
            )

        if parsed.is_noop:
            await self._safe_answer_callback_query(
                callback_id,
                text="Feedback already recorded.",
            )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="noop",
            )

        assert parsed.action is not None and parsed.entity_id is not None
        now_utc = self._now_fn()

        if parsed.action == FeedbackAction.APPROVE:
            video = self._repo.get_video_by_id(parsed.entity_id)
            if video is None:
                await self._safe_answer_callback_query(callback_id, text="Video not found.")
                return BotDispatchResult(
                    handled=True,
                    authorized=True,
                    action="video_not_found",
                    detail=str(parsed.entity_id),
                )
            self._repo.update_video_status(video.id, VideoStatus.APPROVED)
            self._repo.record_feedback_event(
                video_id=video.id,
                watch_target_id=video.watch_target_id,
                telegram_user_id=user_id,
                action=FeedbackAction.APPROVE,
                created_at=now_utc,
            )
            self._maybe_commit()
            await self._safe_answer_callback_query(
                callback_id,
                text="Marked as Approved.",
            )
            if chat_id is not None and message_id is not None:
                await self._telegram.edit_message_reply_markup(
                    chat_id,
                    message_id,
                    reply_markup=build_feedback_recorded_keyboard("Approved"),
                )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action=FeedbackAction.APPROVE.value,
                detail=f"video:{video.id}",
            )

        if parsed.action == FeedbackAction.NOISE:
            video = self._repo.get_video_by_id(parsed.entity_id)
            if video is None:
                await self._safe_answer_callback_query(callback_id, text="Video not found.")
                return BotDispatchResult(
                    handled=True,
                    authorized=True,
                    action="video_not_found",
                    detail=str(parsed.entity_id),
                )
            self._repo.update_video_status(video.id, VideoStatus.NOISE)
            self._repo.record_feedback_event(
                video_id=video.id,
                watch_target_id=video.watch_target_id,
                telegram_user_id=user_id,
                action=FeedbackAction.NOISE,
                created_at=now_utc,
            )
            self._maybe_commit()

            low_signal_warning = False
            warning_target = None
            if video.watch_target_id is not None:
                target = self._repo.get_watch_target(video.watch_target_id)
                if target is not None and target.active:
                    total_votes = target.noise_count + target.approved_count
                    noise_ratio = (
                        target.noise_count / total_votes if total_votes > 0 else 0.0
                    )
                    if (
                        target.noise_count >= LOW_SIGNAL_NOISE_MIN_COUNT
                        and noise_ratio >= LOW_SIGNAL_NOISE_MIN_RATIO
                    ):
                        low_signal_warning = True
                        warning_target = target

            await self._safe_answer_callback_query(
                callback_id,
                text=(
                    "Marked as Noise (low-signal target warning)."
                    if low_signal_warning
                    else "Marked as Noise."
                ),
            )
            if chat_id is not None and message_id is not None:
                await self._telegram.edit_message_reply_markup(
                    chat_id,
                    message_id,
                    reply_markup=build_feedback_recorded_keyboard("Marked as Noise"),
                )
            if low_signal_warning and warning_target is not None and chat_id is not None:
                total_votes = warning_target.noise_count + warning_target.approved_count
                ratio_pct = (warning_target.noise_count / total_votes) * 100.0
                mute_cb = build_callback_data(
                    FeedbackAction.MUTE_TARGET,
                    warning_target.id,
                )
                await self._telegram.send_message(
                    chat_id,
                    (
                        f"<b>Low-signal target alert:</b> "
                        f"<code>{_esc(warning_target.query_value)}</code> "
                        f"({warning_target.platform.value}) has "
                        f"<b>{warning_target.noise_count}/{total_votes}</b> noise votes "
                        f"({ratio_pct:.0f}%). Consider muting this target."
                    ),
                    reply_markup={
                        "inline_keyboard": [
                            [{"text": "Mute Target", "callback_data": mute_cb}]
                        ]
                    },
                )
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action=FeedbackAction.NOISE.value,
                detail=f"video:{video.id}",
                low_signal_warning=low_signal_warning,
            )

        # FeedbackAction.MUTE_TARGET
        target = self._repo.get_watch_target(parsed.entity_id)
        if target is None:
            await self._safe_answer_callback_query(callback_id, text="Target not found.")
            return BotDispatchResult(
                handled=True,
                authorized=True,
                action="target_not_found",
                detail=str(parsed.entity_id),
            )
        muted = self._repo.deactivate_watch_target(target.id)
        linked_video = (
            self._repo.get_video_by_telegram_message_id(message_id)
            if message_id is not None
            else None
        )
        self._repo.record_feedback_event(
            video_id=linked_video.id if linked_video is not None else None,
            watch_target_id=muted.id,
            telegram_user_id=user_id,
            action=FeedbackAction.MUTE_TARGET,
            created_at=now_utc,
        )
        self._maybe_commit()
        await self._safe_answer_callback_query(
            callback_id,
            text=f"Muted target: {muted.query_value}",
        )
        if chat_id is not None and message_id is not None:
            await self._telegram.edit_message_reply_markup(
                chat_id,
                message_id,
                reply_markup=build_feedback_recorded_keyboard(
                    f"Target Muted ({muted.query_value[:24]})"
                ),
            )
        return BotDispatchResult(
            handled=True,
            authorized=True,
            action=FeedbackAction.MUTE_TARGET.value,
            detail=f"target:{muted.id}",
        )

    async def run_polling(
        self,
        *,
        poll_timeout: int = 30,
        max_iterations: int | None = None,
    ) -> int:
        """Run local long-polling loop via `getUpdates` without needing a public webhook URL."""
        offset: int | None = None
        processed = 0
        iterations = 0

        while max_iterations is None or iterations < max_iterations:
            iterations += 1
            updates = await self._telegram.get_updates(
                offset=offset,
                timeout=poll_timeout,
                allowed_updates=DEFAULT_ALLOWED_UPDATES,
            )
            for update in updates:
                update_id = update.get("update_id") if isinstance(update, dict) else None
                if isinstance(update_id, int):
                    offset = update_id + 1
                try:
                    await self.handle_update(update)
                    processed += 1
                except Exception:
                    logger.exception(
                        "Unhandled error processing Telegram update_id=%r; skipping update and continuing polling",
                        update_id,
                    )

        return processed
