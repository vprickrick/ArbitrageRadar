"""FastAPI Telegram webhook server with secret-token header verification."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, status

from src.bot.handlers import BotHandler

WEBHOOK_SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"


def create_app(
    handler: BotHandler,
    *,
    webhook_secret: str | None = None,
) -> FastAPI:
    """Create FastAPI app exposing `GET /health` and `POST /webhooks/telegram`."""
    expected_secret = (webhook_secret or "").strip()

    app = FastAPI(
        title="Arbitrar Telegram Bot Webhook",
        version="0.4.0",
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhooks/telegram")
    async def telegram_webhook(
        request: Request,
        x_telegram_bot_api_secret_token: str | None = Header(
            default=None,
            alias=WEBHOOK_SECRET_HEADER,
        ),
    ) -> dict[str, Any]:
        if not expected_secret:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Telegram webhook secret is not configured",
            )
        provided = x_telegram_bot_api_secret_token or ""
        if not hmac.compare_digest(provided, expected_secret):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Telegram webhook secret token",
            )

        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Malformed JSON update payload",
            ) from exc

        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Telegram update payload must be a JSON object",
            )

        result = await handler.handle_update(payload)
        return {
            "ok": True,
            "handled": result.handled,
            "authorized": result.authorized,
            "action": result.action,
        }

    return app
