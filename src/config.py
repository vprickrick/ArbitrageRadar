"""Environment-driven application configuration."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    postgres_connect_timeout: int = Field(
        default=15,
        ge=15,
        alias="POSTGRES_CONNECT_TIMEOUT",
    )

    # Phase 2: Multimodal LLM settings
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        alias="LLM_BASE_URL",
    )
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_fallback_model: str | None = Field(
        default=None,
        alias="LLM_FALLBACK_MODEL",
    )
    llm_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        alias="LLM_TIMEOUT_SECONDS",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="EMBEDDING_MODEL",
    )

    # Phase 3: Apify live scraper settings
    apify_api_token: str | None = Field(default=None, alias="APIFY_API_TOKEN")
    apify_tiktok_actor: str = Field(
        default="clockworks~tiktok-scraper",
        alias="APIFY_TIKTOK_ACTOR",
    )
    apify_instagram_actor: str = Field(
        default="apify~instagram-scraper",
        alias="APIFY_INSTAGRAM_ACTOR",
    )
    creator_cache_hours: int = Field(
        default=24,
        ge=0,
        alias="CREATOR_CACHE_HOURS",
    )

    # Phase 4: Telegram notifications, bot & webhook settings
    telegram_bot_token: str | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(default=None, alias="TELEGRAM_CHAT_ID")
    telegram_allowed_user_ids: str = Field(
        default="",
        alias="TELEGRAM_ALLOWED_USER_IDS",
    )
    telegram_webhook_secret: str | None = Field(
        default=None,
        alias="TELEGRAM_WEBHOOK_SECRET",
    )

    def parsed_allowed_user_ids(self) -> frozenset[int]:
        """Parse comma-separated Telegram numeric user IDs into a frozenset."""
        raw = (self.telegram_allowed_user_ids or "").strip()
        if not raw:
            return frozenset()
        ids: set[int] = set()
        for part in raw.split(","):
            token = part.strip()
            if not token:
                continue
            ids.add(int(token))
        return frozenset(ids)


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
