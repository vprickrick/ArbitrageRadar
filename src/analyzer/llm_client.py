"""Multimodal LLM client protocol and OpenAI-compatible HTTP implementation."""

from __future__ import annotations

import json
import logging
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

from src.analyzer.prompts import build_analysis_messages
from src.analyzer.schemas import (
    FormatAnalysisRequest,
    FormatAnalysisResult,
    MalformedLLMResponseError,
    parse_format_analysis_response,
)
from src.config import get_settings

logger = logging.getLogger(__name__)

RETRYABLE_LLM_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
FALLBACK_TRIGGER_HTTP_STATUSES = frozenset({429, 503})
DEFAULT_LLM_MAX_RETRIES = 5
DEFAULT_LLM_BACKOFF_BASE_SECONDS = 5.0
DEFAULT_LLM_BACKOFF_MAX_SECONDS = 60.0
DEFAULT_LLM_JITTER_RATIO = 0.15


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
        return parsed if parsed >= 0 else None
    except ValueError:
        return None


class LLMClientError(RuntimeError):
    """Raised when an upstream LLM HTTP request fails or cannot be authenticated."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MultimodalLLMClient(Protocol):
    """Provider-agnostic interface for multimodal video format deconstruction."""

    def analyze_format(self, request: FormatAnalysisRequest) -> FormatAnalysisResult:
        """Analyze video frames/clip + transcript and return a strictly validated result."""


def build_openai_chat_payload(
    request: FormatAnalysisRequest,
    *,
    model: str,
) -> dict[str, Any]:
    """Construct an OpenAI-compatible multimodal chat-completions request body."""
    system_prompt, user_prompt = build_analysis_messages(request)
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]

    for frame in request.media.key_frames:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{frame.mime_type};base64,{frame.data_base64}",
                },
            }
        )

    if request.media.video_clip is not None:
        clip = request.media.video_clip
        user_content.append(
            {
                "type": "video_url",
                "video_url": {
                    "url": f"data:{clip.mime_type};base64,{clip.data_base64}",
                },
            }
        )

    return {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }


class OpenAICompatibleMultimodalClient:
    """Stdlib HTTP client targeting any OpenAI-compatible multimodal JSON endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = DEFAULT_LLM_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_LLM_BACKOFF_BASE_SECONDS,
        backoff_max_seconds: float = DEFAULT_LLM_BACKOFF_MAX_SECONDS,
        jitter_fn: Callable[[float], float] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.llm_api_key
        self._base_url = (base_url or settings.llm_base_url).rstrip("/")
        self._model = model or settings.llm_model
        raw_fallback = (
            fallback_model
            if fallback_model is not None
            else settings.llm_fallback_model
        )
        cleaned_fallback = (raw_fallback or "").strip()
        self._fallback_model: str | None = (
            cleaned_fallback
            if cleaned_fallback and cleaned_fallback != self._model
            else None
        )
        self._timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.llm_timeout_seconds
        )
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._backoff_max_seconds = backoff_max_seconds
        self._jitter_fn = jitter_fn
        self._sleep_fn = sleep_fn

    def _compute_backoff_delay(
        self,
        attempt: int,
        retry_after: float | None,
    ) -> float:
        if retry_after is not None:
            return retry_after
        base_delay = min(
            self._backoff_base_seconds * (2**attempt),
            self._backoff_max_seconds,
        )
        jitter = (
            self._jitter_fn(base_delay)
            if self._jitter_fn is not None
            else random.uniform(0.0, base_delay * DEFAULT_LLM_JITTER_RATIO)
        )
        return min(max(0.0, base_delay + jitter), self._backoff_max_seconds)

    def _request_completion(
        self,
        request: FormatAnalysisRequest,
        *,
        model: str,
        max_retries: int,
    ) -> str:
        payload = build_openai_chat_payload(request, model=model)
        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self._base_url}/chat/completions",
            data=body_bytes,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in RETRYABLE_LLM_HTTP_STATUSES and attempt < max_retries:
                    retry_after_header = (
                        exc.headers.get("Retry-After") if exc.headers is not None else None
                    )
                    retry_after = _parse_retry_after(retry_after_header)
                    delay = self._compute_backoff_delay(attempt, retry_after)
                    attempt += 1
                    logger.warning(
                        "LLM endpoint (model=%s) returned HTTP %d; retrying %d/%d in %.2fs",
                        model,
                        exc.code,
                        attempt,
                        max_retries,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue
                raise LLMClientError(
                    f"LLM endpoint returned HTTP {exc.code}: {detail[:300]}",
                    status_code=exc.code,
                ) from exc
            except urllib.error.URLError as exc:
                raise LLMClientError(f"Failed to reach LLM endpoint: {exc}") from exc

    def analyze_format(self, request: FormatAnalysisRequest) -> FormatAnalysisResult:
        if not self._api_key:
            raise LLMClientError(
                "LLM_API_KEY is not configured; set it in .env or pass api_key explicitly."
            )

        try:
            raw_body = self._request_completion(
                request,
                model=self._model,
                max_retries=self._max_retries,
            )
        except LLMClientError as primary_exc:
            if (
                self._fallback_model is not None
                and primary_exc.status_code in FALLBACK_TRIGGER_HTTP_STATUSES
            ):
                logger.warning(
                    "Primary LLM model %r exhausted retries with HTTP %d; "
                    "attempting single fallback request with model=%r",
                    self._model,
                    primary_exc.status_code,
                    self._fallback_model,
                )
                raw_body = self._request_completion(
                    request,
                    model=self._fallback_model,
                    max_retries=0,
                )
            else:
                raise

        try:
            envelope = json.loads(raw_body)
            content = envelope["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise MalformedLLMResponseError(
                f"Unexpected LLM chat completion envelope: {exc}"
            ) from exc

        return parse_format_analysis_response(content)
