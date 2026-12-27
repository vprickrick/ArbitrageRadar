"""Telegram on-demand bot handlers and FastAPI webhook server."""

from src.bot.app import create_app
from src.bot.handlers import (
    DEFAULT_MAX_SCAN_CANDIDATES,
    LOW_SIGNAL_NOISE_MIN_COUNT,
    LOW_SIGNAL_NOISE_MIN_RATIO,
    BotDispatchResult,
    BotHandler,
)

__all__ = [
    "DEFAULT_MAX_SCAN_CANDIDATES",
    "LOW_SIGNAL_NOISE_MIN_COUNT",
    "LOW_SIGNAL_NOISE_MIN_RATIO",
    "BotDispatchResult",
    "BotHandler",
    "create_app",
]
