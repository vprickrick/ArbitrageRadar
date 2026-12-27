"""Format clustering: match repeat breakouts to existing `formats` via taxonomy or embeddings."""

from __future__ import annotations

import json
import logging
import math
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

from src.analyzer.schemas import FormatAnalysisResult, FormatClusterMatch
from src.config import get_settings
from src.db.repository import Repository
from src.models.domain import BarrierToEntry, FormatRecord, MarketStage

logger = logging.getLogger(__name__)

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "video",
        "format",
    }
)


class EmbeddingProviderError(RuntimeError):
    """Raised when an upstream embedding request fails or returns invalid vectors."""


class EmbeddingProvider(Protocol):
    """Optional embedding provider for semantic format clustering."""

    def embed(self, text: str) -> Sequence[float]:
        """Return a dense embedding vector for `text`."""


class OpenAICompatibleEmbeddingProvider:
    """Stdlib HTTP embedding client targeting OpenAI-compatible `/embeddings` endpoints."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.llm_api_key
        self._base_url = (base_url or settings.llm_base_url).rstrip("/")
        self._model = model or settings.embedding_model
        self._timeout_seconds = timeout_seconds

    def embed(self, text: str) -> tuple[float, ...]:
        if not self._api_key:
            raise EmbeddingProviderError(
                "LLM_API_KEY is not configured for embedding generation."
            )
        payload = json.dumps({"model": self._model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self._base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8")
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            raise EmbeddingProviderError(f"Embedding request failed: {exc}") from exc

        try:
            parsed = json.loads(raw_body)
            vector = parsed["data"][0]["embedding"]
            return tuple(float(x) for x in vector)
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise EmbeddingProviderError(f"Malformed embedding response: {exc}") from exc


def _singularize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_tokens(text: str, *, drop_stopwords: bool = True) -> tuple[str, ...]:
    """Tokenize, lowercase, singularize, and optionally drop filler words."""
    raw_tokens = [tok for tok in _NON_ALNUM_PATTERN.split(text.lower()) if tok]
    normalized: list[str] = []
    for tok in raw_tokens:
        stem = _singularize_token(tok)
        if drop_stopwords and stem in _STOPWORDS:
            continue
        normalized.append(stem)
    if not normalized and raw_tokens:
        return tuple(_singularize_token(tok) for tok in raw_tokens)
    return tuple(normalized)


def normalize_archetype_slug(archetype: str) -> str:
    """Build a canonical hyphenated slug from a `format_archetype` name."""
    tokens = normalize_tokens(archetype, drop_stopwords=True)
    if not tokens:
        fallback = _NON_ALNUM_PATTERN.sub("-", archetype.strip().lower()).strip("-")
        return fallback or "unnamed-format"
    return "-".join(tokens)


def format_cluster_text(archetype: str, hook_pattern: str | None) -> str:
    """Combine archetype and hook pattern into a consistent string for embedding lookup."""
    hook = (hook_pattern or "").strip()
    if hook:
        return f"archetype: {archetype.strip()} | hook: {hook}"
    return f"archetype: {archetype.strip()}"


def _dice_similarity(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> float:
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    return (2.0 * overlap) / (len(tokens_a) + len(tokens_b))


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity clamped to `[0.0, 1.0]`."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Embedding vectors must be non-empty and of equal length")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


def compute_taxonomy_similarity(
    archetype_a: str,
    hook_a: str | None,
    archetype_b: str,
    hook_b: str | None,
) -> tuple[float, float]:
    """Return `(combined_similarity, archetype_similarity)` using normalized taxonomy tokens."""
    arch_tokens_a = frozenset(normalize_tokens(archetype_a, drop_stopwords=True))
    arch_tokens_b = frozenset(normalize_tokens(archetype_b, drop_stopwords=True))
    archetype_sim = _dice_similarity(arch_tokens_a, arch_tokens_b)

    hook_tokens_a = frozenset(normalize_tokens(hook_a or "", drop_stopwords=True))
    hook_tokens_b = frozenset(normalize_tokens(hook_b or "", drop_stopwords=True))
    if hook_tokens_a and hook_tokens_b:
        hook_sim = _dice_similarity(hook_tokens_a, hook_tokens_b)
        combined = 0.70 * archetype_sim + 0.30 * hook_sim
    else:
        combined = archetype_sim

    return max(0.0, min(1.0, combined)), max(0.0, min(1.0, archetype_sim))


def _unique_slug(base_slug: str, existing_slugs: set[str]) -> str:
    if base_slug not in existing_slugs:
        return base_slug
    suffix = 2
    while f"{base_slug}-{suffix}" in existing_slugs:
        suffix += 1
    return f"{base_slug}-{suffix}"


class FormatClusterer:
    """Matches analyzed videos to existing `formats` rows or creates new canonical formats."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_threshold: float = 0.85,
        lexical_threshold: float = 0.72,
        min_archetype_similarity: float = 0.55,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._embedding_threshold = embedding_threshold
        self._lexical_threshold = lexical_threshold
        self._min_archetype_similarity = min_archetype_similarity
        self._embedding_cache: dict[str, tuple[float, ...]] = {}

    def _get_embedding(self, text: str) -> tuple[float, ...]:
        assert self._embedding_provider is not None
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached
        vector = tuple(float(x) for x in self._embedding_provider.embed(text))
        self._embedding_cache[text] = vector
        return vector

    def match_or_create(
        self,
        analysis: FormatAnalysisResult,
        repo: Repository,
        *,
        seen_at: datetime,
    ) -> FormatClusterMatch:
        """Link `analysis` to an existing `formats` row if similar, else create a new row."""
        existing_formats = repo.list_formats()
        candidate_slug = normalize_archetype_slug(analysis.format_archetype)
        candidate_hook = analysis.hook_0_3s.to_hook_pattern()

        # 1. Exact canonical slug match (fast deterministic path)
        for fmt in existing_formats:
            if (
                fmt.slug == candidate_slug
                or normalize_archetype_slug(fmt.archetype) == candidate_slug
            ):
                touched = repo.touch_format(
                    fmt.id,
                    seen_at=seen_at,
                    barrier_to_entry=analysis.barrier_to_entry,
                )
                return FormatClusterMatch(
                    format_record=touched,
                    created=False,
                    similarity_score=1.0,
                    match_strategy="exact_slug",
                )

        # 2. Embedding cosine similarity match (when an EmbeddingProvider is supplied)
        if self._embedding_provider is not None and existing_formats:
            try:
                candidate_vec = self._get_embedding(
                    format_cluster_text(analysis.format_archetype, candidate_hook)
                )
                best_fmt: FormatRecord | None = None
                best_score = -1.0
                for fmt in existing_formats:
                    existing_vec = self._get_embedding(
                        format_cluster_text(fmt.archetype, fmt.hook_pattern)
                    )
                    score = cosine_similarity(candidate_vec, existing_vec)
                    if score > best_score:
                        best_score = score
                        best_fmt = fmt

                if best_fmt is not None and best_score >= self._embedding_threshold:
                    touched = repo.touch_format(
                        best_fmt.id,
                        seen_at=seen_at,
                        barrier_to_entry=analysis.barrier_to_entry,
                    )
                    return FormatClusterMatch(
                        format_record=touched,
                        created=False,
                        similarity_score=round(best_score, 6),
                        match_strategy="embedding",
                    )
            except (EmbeddingProviderError, ValueError) as exc:
                logger.warning(
                    "Embedding lookup failed (%s); falling back to lexical format clustering",
                    exc,
                )

        # 3. Normalized taxonomy + hook lexical similarity match
        best_lex_fmt: FormatRecord | None = None
        best_lex_score = -1.0
        for fmt in existing_formats:
            combined_sim, archetype_sim = compute_taxonomy_similarity(
                analysis.format_archetype,
                candidate_hook,
                fmt.archetype,
                fmt.hook_pattern,
            )
            if archetype_sim < self._min_archetype_similarity:
                continue
            # Also allow pure strong archetype match (>= 0.78) even if hooks differ slightly
            effective_score = max(combined_sim, archetype_sim) if archetype_sim >= 0.78 else combined_sim
            if effective_score > best_lex_score:
                best_lex_score = effective_score
                best_lex_fmt = fmt

        if best_lex_fmt is not None and best_lex_score >= self._lexical_threshold:
            touched = repo.touch_format(
                best_lex_fmt.id,
                seen_at=seen_at,
                barrier_to_entry=analysis.barrier_to_entry,
            )
            return FormatClusterMatch(
                format_record=touched,
                created=False,
                similarity_score=round(best_lex_score, 6),
                match_strategy="taxonomy_lexical",
            )

        # 4. No existing format matched -> create new canonical format in `unverified` stage
        existing_slugs = {fmt.slug for fmt in existing_formats}
        slug = _unique_slug(candidate_slug, existing_slugs)
        display_name = analysis.format_archetype.strip()
        created = repo.create_format(
            slug=slug,
            name=display_name,
            archetype=display_name,
            hook_pattern=candidate_hook,
            barrier_to_entry=BarrierToEntry(analysis.barrier_to_entry),
            market_stage=MarketStage.UNVERIFIED,
            seen_at=seen_at,
        )
        return FormatClusterMatch(
            format_record=created,
            created=True,
            similarity_score=0.0,
            match_strategy="created_new",
        )
