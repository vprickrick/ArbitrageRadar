"""Async Telegram Bot API client, HTML-safe digest formatter, and rate-limited dispatcher."""

from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from typing import Any

import httpx

from src.db.repository import Repository
from src.models.domain import (
    BarrierToEntry,
    DigestCandidate,
    FeedbackAction,
    MarketStage,
    PersistedVideo,
    PoolType,
    RecommendedPlay,
    StrictDomainModel,
)

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE_URL = "https://api.telegram.org"
TELEGRAM_MESSAGE_MAX_CHARS = 4096
TELEGRAM_SAFE_MAX_CHARS = 4095
TELEGRAM_CALLBACK_DATA_MAX_BYTES = 64
DEFAULT_ALLOWED_UPDATES: tuple[str, ...] = ("message", "callback_query")
DEFAULT_RATE_LIMIT_SECONDS = 1.1

_ACTION_TO_CODE: dict[FeedbackAction, str] = {
    FeedbackAction.APPROVE: "ap",
    FeedbackAction.NOISE: "ns",
    FeedbackAction.MUTE_TARGET: "mt",
}
_CODE_TO_ACTION: dict[str, FeedbackAction] = {
    code: action for action, code in _ACTION_TO_CODE.items()
}

_PLAY_LABELS: dict[RecommendedPlay, str] = {
    RecommendedPlay.PLAY1_OUTEXECUTE: "Play #1 Out-Execute",
    RecommendedPlay.PLAY2_PORT: "Play #2 Port",
    RecommendedPlay.PLAY3_SCALE: "Play #3 Scale",
}

_STAGE_LABELS: dict[MarketStage, str] = {
    MarketStage.EARLY_ARBITRAGE: "EARLY ARBITRAGE",
    MarketStage.PEAKING: "PEAKING",
    MarketStage.SATURATED: "SATURATED",
    MarketStage.UNVERIFIED: "UNVERIFIED",
}


class TelegramError(RuntimeError):
    """Base error raised for Telegram Bot API failures."""


class TelegramAPIError(TelegramError):
    """Raised when Telegram returns an error HTTP status or `ok=false` envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_code: int | None = None,
        description: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.description = description


class ParsedCallback(StrictDomainModel):
    """Validated inline-button callback payload."""

    action: FeedbackAction | None = None
    entity_id: int | None = None
    is_noop: bool = False


class DigestDeliverySummary(StrictDomainModel):
    """Summary returned after dispatching un-alerted analyzed outlier cards."""

    attempted: int
    sent: int
    failed: int
    video_ids_sent: tuple[int, ...] = ()
    errors: tuple[str, ...] = ()


def validate_callback_data(raw: str) -> str:
    """Enforce Telegram's strict 1..64 UTF-8 byte limit on `callback_data`."""
    if not raw:
        raise ValueError("callback_data must be non-empty")
    encoded_len = len(raw.encode("utf-8"))
    if encoded_len > TELEGRAM_CALLBACK_DATA_MAX_BYTES:
        raise ValueError(
            f"callback_data exceeds {TELEGRAM_CALLBACK_DATA_MAX_BYTES} UTF-8 bytes "
            f"(got {encoded_len} bytes)"
        )
    return raw


def build_callback_data(action: FeedbackAction, entity_id: int) -> str:
    """Build compact callback payload (`fb:ap:<id>`, `fb:ns:<id>`, `fb:mt:<id>`)."""
    if entity_id < 1:
        raise ValueError(f"entity_id must be >= 1 (got {entity_id})")
    code = _ACTION_TO_CODE[action]
    return validate_callback_data(f"fb:{code}:{entity_id}")


def parse_callback_data(raw: str) -> ParsedCallback:
    """Strictly parse and validate inline keyboard `callback_data`."""
    validate_callback_data(raw)
    if raw == "fb:noop":
        return ParsedCallback(action=None, entity_id=None, is_noop=True)

    parts = raw.split(":")
    if len(parts) != 3 or parts[0] != "fb":
        raise ValueError(f"Malformed callback_data: {raw!r}")

    action = _CODE_TO_ACTION.get(parts[1])
    if action is None:
        raise ValueError(f"Unknown callback action code: {parts[1]!r}")

    if not parts[2].isdigit():
        raise ValueError(f"Callback entity_id must be a positive integer: {parts[2]!r}")
    entity_id = int(parts[2])
    if entity_id < 1:
        raise ValueError(f"Callback entity_id must be >= 1: {entity_id}")

    return ParsedCallback(action=action, entity_id=entity_id, is_noop=False)


def build_digest_keyboard(
    video_pk: int,
    watch_target_id: int | None = None,
) -> dict[str, Any]:
    """Build inline feedback buttons with <=64-byte UTF-8 `callback_data`."""
    rows: list[list[dict[str, str]]] = [
        [
            {
                "text": "Approve",
                "callback_data": build_callback_data(FeedbackAction.APPROVE, video_pk),
            },
            {
                "text": "Noise",
                "callback_data": build_callback_data(FeedbackAction.NOISE, video_pk),
            },
        ]
    ]
    if watch_target_id is not None:
        rows.append(
            [
                {
                    "text": "Mute Target",
                    "callback_data": build_callback_data(
                        FeedbackAction.MUTE_TARGET,
                        watch_target_id,
                    ),
                }
            ]
        )
    return {"inline_keyboard": rows}


def build_feedback_recorded_keyboard(label: str) -> dict[str, Any]:
    """Build single-button status keyboard shown after operator feedback is recorded."""
    return {
        "inline_keyboard": [
            [{"text": label, "callback_data": validate_callback_data("fb:noop")}]
        ]
    }


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def _format_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def _truncate_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3].rstrip() + "..."


def _safe_href(raw_url: str) -> str:
    trimmed = raw_url.strip()
    lower = trimmed.lower()
    if lower.startswith("https://") or lower.startswith("http://"):
        return f'<a href="{_esc(trimmed)}">Open Original Video</a>'
    return _esc(trimmed)


def _render_digest_card(
    candidate: DigestCandidate,
    *,
    field_limit: int,
    rationale_limit: int,
) -> str:
    video = candidate.video
    niche = candidate.niche
    creator = candidate.creator
    fmt = candidate.format_record
    snap = candidate.latest_snapshot
    payload = video.analysis_payload or {}

    pool_label = "TARGET" if niche.pool_type == PoolType.TARGET else "DONOR"
    stage = (
        snap.market_stage
        if snap is not None
        else (fmt.market_stage if fmt is not None else MarketStage.UNVERIFIED)
    )
    stage_label = _STAGE_LABELS[stage]
    platform_label = video.platform.value.upper()

    arb_text = (
        f"{video.arbitrage_ratio:.1f}x"
        if video.arbitrage_ratio is not None
        else "n/a"
    )
    niche_rel_text = (
        f"{video.niche_relative_ratio:.1f}x"
        if video.niche_relative_ratio is not None
        else "n/a"
    )

    play_label = (
        _PLAY_LABELS[video.recommended_play]
        if video.recommended_play is not None
        else "Unassigned"
    )
    exec_gap = (
        f"{video.execution_gap_score}/10"
        if video.execution_gap_score is not None
        else "n/a"
    )
    transfer_score = (
        f"{video.transferability_score}/10"
        if video.transferability_score is not None
        else "n/a"
    )

    raw_barrier = payload.get("barrier_to_entry")
    if isinstance(raw_barrier, str) and raw_barrier:
        barrier_text = raw_barrier
    elif fmt is not None:
        barrier_text = fmt.barrier_to_entry.value
    else:
        barrier_text = BarrierToEntry.UNKNOWN.value

    raw_archetype = str(
        payload.get("format_archetype")
        or (fmt.archetype if fmt is not None else "Unknown format")
    )
    raw_retention = str(payload.get("retention_mechanism") or "n/a")
    raw_rationale = str(payload.get("recommended_play_rationale") or "")

    hook = payload.get("hook_0_3s")
    if isinstance(hook, dict):
        hook_visual = str(hook.get("visual_pattern_interrupt") or "")
        hook_text = str(hook.get("on_screen_text") or "")
        hook_spoken = str(hook.get("opening_spoken_line") or "")
    else:
        hook_visual = str(fmt.hook_pattern if fmt and fmt.hook_pattern else "")
        hook_text = ""
        hook_spoken = ""

    handle_clean = creator.handle.lstrip("@")
    lines = [
        (
            f"<b>[{_esc(stage_label)}]</b> {_esc(platform_label)} | "
            f"{_esc(_truncate_text(niche.name, 80))} ({pool_label})"
        ),
        (
            f"Creator: <b>@{_esc(_truncate_text(handle_clean, 60))}</b> "
            f"({_format_count(creator.follower_count)} followers)"
        ),
        (
            f"Views: <b>{_format_count(video.views)}</b> | "
            f"Arbitrage: <b>{arb_text}</b> | Niche Rel: {niche_rel_text}"
        ),
        (
            f"Play: <b>{_esc(play_label)}</b> | "
            f"Exec Gap: {exec_gap} | Transfer: {transfer_score} | "
            f"Barrier: {_esc(_truncate_text(barrier_text, 20))}"
        ),
        f"<b>Format:</b> {_esc(_truncate_text(raw_archetype, field_limit))}",
    ]

    hook_parts: list[str] = []
    if hook_visual:
        hook_parts.append(f"Visual: {_esc(_truncate_text(hook_visual, field_limit))}")
    if hook_text:
        hook_parts.append(f"Text: {_esc(_truncate_text(hook_text, field_limit))}")
    if hook_spoken:
        hook_parts.append(f"Spoken: {_esc(_truncate_text(hook_spoken, field_limit))}")
    hook_summary = " | ".join(hook_parts) if hook_parts else "n/a"
    lines.append(f"<b>0-3s Hook:</b> {hook_summary}")

    lines.append(
        f"<b>Retention:</b> {_esc(_truncate_text(raw_retention, field_limit))}"
    )
    if raw_rationale and rationale_limit > 0:
        lines.append(
            f"<b>Rationale:</b> {_esc(_truncate_text(raw_rationale, rationale_limit))}"
        )

    lines.append(f"Link: {_safe_href(video.raw_url)}")
    return "\n".join(lines)


def format_digest_card(
    candidate: DigestCandidate,
    *,
    max_chars: int = TELEGRAM_SAFE_MAX_CHARS,
) -> str:
    """Format an HTML-escaped digest card strictly below Telegram's 4,096-char limit."""
    effective_limit = min(max_chars, TELEGRAM_SAFE_MAX_CHARS)
    if effective_limit < 64:
        raise ValueError("max_chars must be >= 64")

    budgets = (
        (320, 420),
        (200, 260),
        (120, 160),
        (60, 80),
        (32, 0),
        (16, 0),
    )
    for field_limit, rationale_limit in budgets:
        rendered = _render_digest_card(
            candidate,
            field_limit=field_limit,
            rationale_limit=rationale_limit,
        )
        if len(rendered) <= effective_limit:
            return rendered

    # Final safety fallback (plain escaped text, never cuts an HTML tag in half)
    minimal = (
        f"[{candidate.video.platform.value.upper()}] "
        f"@{candidate.creator.handle.lstrip('@')} | "
        f"{_format_count(candidate.video.views)} views | "
        f"{candidate.video.raw_url}"
    )
    return _esc(_truncate_text(minimal, effective_limit))[:effective_limit]


class TelegramClient:
    """Lightweight async Telegram Bot API client built on `httpx.AsyncClient`."""

    def __init__(
        self,
        bot_token: str,
        *,
        base_url: str = TELEGRAM_API_BASE_URL,
        timeout_seconds: float = 35.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not bot_token or not bot_token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN must be configured and non-empty")
        self._bot_token = bot_token.strip()
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def __aenter__(self) -> TelegramClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _endpoint(self, method: str) -> str:
        return f"{self._base_url}/bot{self._bot_token}/{method}"

    async def _post(self, method: str, payload: dict[str, Any]) -> Any:
        url = self._endpoint(method)
        response = await self._client.post(url, json=payload)
        try:
            data = response.json()
        except ValueError as exc:
            raise TelegramAPIError(
                f"Telegram {method} returned non-JSON response (HTTP {response.status_code})",
                status_code=response.status_code,
            ) from exc

        if response.status_code >= 400 or not isinstance(data, dict) or not data.get("ok"):
            desc = (
                str(data.get("description", ""))
                if isinstance(data, dict)
                else str(data)
            )
            err_code = (
                int(data["error_code"])
                if isinstance(data, dict) and isinstance(data.get("error_code"), int)
                else None
            )
            raise TelegramAPIError(
                f"Telegram {method} failed (HTTP {response.status_code}): {desc}",
                status_code=response.status_code,
                error_code=err_code,
                description=desc,
            )
        return data.get("result")

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        parse_mode: str | None = "HTML",
        reply_markup: dict[str, Any] | None = None,
        disable_web_page_preview: bool = True,
    ) -> dict[str, Any]:
        if len(text) >= TELEGRAM_MESSAGE_MAX_CHARS:
            raise ValueError(
                f"Telegram message exceeds {TELEGRAM_MESSAGE_MAX_CHARS - 1} characters "
                f"(got {len(text)})"
            )
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": disable_web_page_preview,
        }
        if parse_mode is not None:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        result = await self._post("sendMessage", payload)
        if not isinstance(result, dict):
            raise TelegramError(f"Unexpected sendMessage result: {result!r}")
        return result

    async def edit_message_reply_markup(
        self,
        chat_id: int | str,
        message_id: int,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any] | bool:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return await self._post("editMessageReplyMarkup", payload)

    async def answer_callback_query(
        self,
        callback_query_id: str,
        *,
        text: str | None = None,
        show_alert: bool = False,
    ) -> bool:
        payload: dict[str, Any] = {
            "callback_query_id": callback_query_id,
            "show_alert": show_alert,
        }
        if text is not None:
            payload["text"] = text[:200]
        return bool(await self._post("answerCallbackQuery", payload))

    async def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 30,
        allowed_updates: Sequence[str] = DEFAULT_ALLOWED_UPDATES,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": list(allowed_updates),
        }
        if offset is not None:
            payload["offset"] = offset
        result = await self._post("getUpdates", payload)
        if not isinstance(result, list):
            raise TelegramError(f"Unexpected getUpdates result: {result!r}")
        return [item for item in result if isinstance(item, dict)]

    async def set_webhook(
        self,
        url: str,
        *,
        secret_token: str | None = None,
        allowed_updates: Sequence[str] = DEFAULT_ALLOWED_UPDATES,
    ) -> bool:
        payload: dict[str, Any] = {
            "url": url,
            "allowed_updates": list(allowed_updates),
        }
        if secret_token:
            payload["secret_token"] = secret_token
        return bool(await self._post("setWebhook", payload))


def hydrate_digest_candidate(
    repo: Repository,
    video: PersistedVideo,
) -> DigestCandidate:
    """Assemble full niche, creator, format, and snapshot context for a video card."""
    niche = repo.get_niche(video.niche_id)
    creator = repo.get_creator_by_id(video.creator_fk)
    format_record = (
        repo.get_format_by_id(video.format_id) if video.format_id is not None else None
    )
    latest_snapshot = None
    if video.format_id is not None:
        snapshots = repo.list_latest_format_snapshots(video.format_id)
        for snap in snapshots:
            if snap.niche_id == video.niche_id:
                latest_snapshot = snap
                break
        if latest_snapshot is None and snapshots:
            latest_snapshot = snapshots[0]
    return DigestCandidate(
        video=video,
        niche=niche,
        creator=creator,
        format_record=format_record,
        latest_snapshot=latest_snapshot,
    )


async def dispatch_digest(
    repo: Repository,
    telegram_client: TelegramClient,
    *,
    chat_id: int | str,
    limit: int = 10,
    rate_limit_seconds: float = DEFAULT_RATE_LIMIT_SECONDS,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now_fn: Callable[[], datetime] | None = None,
) -> DigestDeliverySummary:
    """Send digest cards for un-alerted analyzed outliers and mark delivery only on success."""
    clock = now_fn or (lambda: datetime.now(timezone.utc))
    videos = repo.list_unalerted_analyzed_videos(limit=limit)

    sent_ids: list[int] = []
    errors: list[str] = []

    for index, video in enumerate(videos):
        try:
            candidate = hydrate_digest_candidate(repo, video)
            card_html = format_digest_card(candidate)
            keyboard = build_digest_keyboard(video.id, video.watch_target_id)
            sent_msg = await telegram_client.send_message(
                chat_id=chat_id,
                text=card_html,
                parse_mode="HTML",
                reply_markup=keyboard,
            )
            message_id = sent_msg.get("message_id")
            if not isinstance(message_id, int):
                raise TelegramError(
                    f"Telegram sendMessage did not return integer message_id: {sent_msg!r}"
                )
            repo.mark_video_alerted(
                video.id,
                alerted_at=clock(),
                telegram_message_id=message_id,
            )
            sent_ids.append(video.id)
        except Exception as exc:
            logger.exception("Failed to send Telegram digest for video_id=%s", video.id)
            errors.append(f"video={video.id}: {exc}")

        if index + 1 < len(videos) and rate_limit_seconds > 0:
            await sleep_fn(rate_limit_seconds)

    return DigestDeliverySummary(
        attempted=len(videos),
        sent=len(sent_ids),
        failed=len(errors),
        video_ids_sent=tuple(sent_ids),
        errors=tuple(errors),
    )
