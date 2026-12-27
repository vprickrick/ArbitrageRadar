"""End-to-end CLI runner: migrate, seed, and capped 2-pass scan (+ optional Phase 2 analyzer)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.analyzer.clustering import FormatClusterer, OpenAICompatibleEmbeddingProvider
from src.analyzer.llm_client import MultimodalLLMClient, OpenAICompatibleMultimodalClient
from src.analyzer.media import DownloadedMediaExtractor, MediaExtractor, StaticMediaExtractor
from src.analyzer.schemas import AnalysisBatchSummary, ExtractedMedia, KeyFrame
from src.analyzer.worker import run_analysis_batch
from src.bot.handlers import BotHandler
from src.config import Settings, get_settings
from src.db.connection import connect_postgres, open_connection
from src.db.migrate import DEFAULT_MIGRATIONS_DIR, apply_migrations
from src.db.repository import InMemoryRepository, PostgresRepository, Repository
from src.models.domain import PersistedVideo, ScanRunSummary, StrictDomainModel, TriggerType
from src.notifications.telegram import (
    DEFAULT_RATE_LIMIT_SECONDS,
    TelegramClient,
    dispatch_digest,
)
from src.pipeline.ingestion import run_niche_scan
from src.scrapers.apify_adapter import ApifyScraperAdapter
from src.scrapers.base import ScraperAdapter
from src.scrapers.fixture_adapter import DEFAULT_FIXTURES_DIR, FixtureScraperAdapter
from src.seeding import DEFAULT_NICHES_CONFIG_PATH, seed_niches_from_yaml


class ScanFunnelReport(StrictDomainModel):
    """Concise cost/funnel metrics printed by `python -m src.cli scan`."""

    mode: Literal["fixture", "live"]
    niche_slug: str
    pass1_fetched: int
    pass1_survivors: int
    pass1_dropped_views: int = 0
    pass1_dropped_recency: int = 0
    skipped_non_video: int = 0
    skipped_slideshows: int = 0
    pass2_fetched: int
    pass2_cached_skipped: int
    pass2_capped: int
    pass2_failed: int = 0
    pass2_rejected_follower_min: int = 0
    pass2_rejected_follower_max: int = 0
    pass2_ad_suspect: int = 0
    pass2_below_arbitrage_ratio: int = 0
    outliers_flagged: int
    analyzed: int
    formats_updated: int

    def format_line(self) -> str:
        return (
            f"pass1_fetched={self.pass1_fetched} -> "
            f"pass1_survivors={self.pass1_survivors} -> "
            f"pass2_fetched={self.pass2_fetched} -> "
            f"outliers_flagged={self.outliers_flagged} -> "
            f"analyzed={self.analyzed} -> "
            f"formats_updated={self.formats_updated}"
        )


def _parse_reference_time(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _default_fixture_media(video: PersistedVideo) -> ExtractedMedia:
    return ExtractedMedia(
        platform=video.platform,
        video_id=video.video_id,
        transcript="[no spoken audio]",
        key_frames=(KeyFrame(timestamp_seconds=0.0, data_base64="Zml4dHVyZQ=="),),
        source_url=video.raw_url,
    )


def _build_default_clusterer(settings: Settings) -> FormatClusterer:
    """Wire `OpenAICompatibleEmbeddingProvider` when `LLM_API_KEY` + `EMBEDDING_MODEL` are set."""
    embedding_model = (settings.embedding_model or "").strip()
    if settings.llm_api_key and embedding_model:
        return FormatClusterer(
            embedding_provider=OpenAICompatibleEmbeddingProvider(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=embedding_model,
            )
        )
    return FormatClusterer()


def execute_scan_funnel(
    *,
    mode: Literal["fixture", "live"],
    niche_slug: str,
    repo: Repository,
    adapter: ScraperAdapter,
    max_candidates: int = 20,
    max_pass2: int = 10,
    creator_cache_hours: int = 24,
    analyze: bool = False,
    trigger_type: TriggerType = TriggerType.MANUAL,
    reference_time: datetime | None = None,
    media_extractor: MediaExtractor | None = None,
    llm_client: MultimodalLLMClient | None = None,
    clusterer: FormatClusterer | None = None,
) -> tuple[ScanFunnelReport, ScanRunSummary, AnalysisBatchSummary | None]:
    """Run Pass 1 -> Filter -> Pass 2 -> Score -> Persist -> optional Phase 2 analyzer."""
    ref_utc = reference_time or datetime.now(timezone.utc)
    niche = repo.get_niche_by_slug(niche_slug)
    targets = repo.list_watch_targets(niche.id, active_only=True)

    scan_summary = run_niche_scan(
        niche,
        targets,
        adapter,
        repo,
        trigger_type=trigger_type,
        reference_time=ref_utc,
        max_candidates=max_candidates,
        max_creators_pass2=max_pass2,
        creator_cache_hours=creator_cache_hours,
    )

    analysis_summary: AnalysisBatchSummary | None = None
    if analyze:
        extractor = media_extractor or (
            StaticMediaExtractor(default_factory=_default_fixture_media)
            if mode == "fixture"
            else DownloadedMediaExtractor()
        )
        client = llm_client or OpenAICompatibleMultimodalClient()
        if clusterer is not None:
            active_clusterer = clusterer
        elif llm_client is None:
            active_clusterer = _build_default_clusterer(get_settings())
        else:
            active_clusterer = FormatClusterer()
        analysis_summary = run_analysis_batch(
            repo,
            media_extractor=extractor,
            llm_client=client,
            clusterer=active_clusterer,
            reference_time=ref_utc,
            niche_id=niche.id,
        )

    analyzed_total = (
        analysis_summary.analyzed_count + analysis_summary.downgraded_luck_count
        if analysis_summary is not None
        else 0
    )
    formats_updated = (
        analysis_summary.snapshots_updated if analysis_summary is not None else 0
    )

    report = ScanFunnelReport(
        mode=mode,
        niche_slug=niche.slug,
        pass1_fetched=scan_summary.items_scraped_pass1,
        pass1_survivors=scan_summary.pass1_survivors,
        pass1_dropped_views=scan_summary.pass1_dropped_views,
        pass1_dropped_recency=scan_summary.pass1_dropped_recency,
        skipped_non_video=scan_summary.skipped_non_video,
        skipped_slideshows=scan_summary.skipped_slideshows,
        pass2_fetched=scan_summary.pass2_creators_fetched,
        pass2_cached_skipped=scan_summary.pass2_creators_cached_skipped,
        pass2_capped=scan_summary.pass2_creators_capped,
        pass2_failed=scan_summary.pass2_creators_failed,
        pass2_rejected_follower_min=scan_summary.pass2_rejected_follower_min,
        pass2_rejected_follower_max=scan_summary.pass2_rejected_follower_max,
        pass2_ad_suspect=scan_summary.pass2_ad_suspect,
        pass2_below_arbitrage_ratio=scan_summary.pass2_below_arbitrage_ratio,
        outliers_flagged=scan_summary.outliers_flagged,
        analyzed=analyzed_total,
        formats_updated=formats_updated,
    )
    return report, scan_summary, analysis_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Content Arbitrage & Format Intelligence Engine CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # migrate
    migrate_p = subparsers.add_parser(
        "migrate",
        help="Apply versioned SQL migrations in migrations/ in lexical order.",
    )
    migrate_p.add_argument(
        "--migrations-dir",
        type=Path,
        default=DEFAULT_MIGRATIONS_DIR,
        help="Directory containing versioned .sql migrations.",
    )

    # seed
    seed_p = subparsers.add_parser(
        "seed",
        help="Idempotently upsert niches and watch_targets from YAML.",
    )
    seed_p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_NICHES_CONFIG_PATH,
        help="Path to niches YAML config (default: config/niches.yaml).",
    )
    seed_p.add_argument(
        "--deactivate-missing",
        action="store_true",
        default=False,
        help=(
            "Set active = FALSE on any persisted niches or watch_targets not present "
            "in the YAML config (never deletes historical rows)."
        ),
    )

    # scan
    scan_p = subparsers.add_parser(
        "scan",
        help="Run capped 2-pass scan (+ optional Phase 2 format analysis) for a niche.",
    )
    scan_p.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="Scraper mode: offline local fixtures or live Apify REST API.",
    )
    scan_p.add_argument(
        "--niche",
        required=True,
        help="Target or donor niche slug (e.g. viral-entertainment-donor).",
    )
    scan_p.add_argument(
        "--max-candidates",
        type=int,
        default=20,
        help="Hard Pass-1 cap per watch target (default: 20).",
    )
    scan_p.add_argument(
        "--max-pass2",
        type=int,
        default=10,
        help="Hard Pass-2 cap on live creator profile fetches (default: 10).",
    )
    scan_p.add_argument(
        "--analyze",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run Phase 2 multimodal format analyzer on flagged outliers.",
    )
    scan_p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_NICHES_CONFIG_PATH,
        help="Niches YAML used to seed offline repository when running in fixture mode without Postgres.",
    )
    scan_p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="Directory containing tiktok_sample.json / instagram_sample.json for fixture mode.",
    )
    scan_p.add_argument(
        "--reference-time",
        type=str,
        default=None,
        help="Optional UTC ISO-8601 reference timestamp for deterministic runs.",
    )

    # digest
    digest_p = subparsers.add_parser(
        "digest",
        help="Dispatch Telegram digest cards for un-alerted analyzed outliers.",
    )
    digest_p.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of un-alerted analyzed outliers to send (default: 10).",
    )
    digest_p.add_argument(
        "--rate-limit-seconds",
        type=float,
        default=DEFAULT_RATE_LIMIT_SECONDS,
        help="Delay in seconds between outbound Telegram cards (default: 1.1).",
    )

    # run-scheduled
    sched_p = subparsers.add_parser(
        "run-scheduled",
        help="Loop over all active niches, run scan + analyze, and dispatch Telegram digest.",
    )
    sched_p.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="live",
        help="Scraper mode for scheduled sweep (default: live).",
    )
    sched_p.add_argument(
        "--max-candidates",
        type=int,
        default=20,
        help="Hard Pass-1 cap per watch target (default: 20).",
    )
    sched_p.add_argument(
        "--max-pass2",
        type=int,
        default=10,
        help="Hard Pass-2 cap on live creator profile fetches per niche (default: 10).",
    )
    sched_p.add_argument(
        "--analyze",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Phase 2 multimodal analyzer after each niche scan (default: true).",
    )
    sched_p.add_argument(
        "--digest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dispatch Telegram digest after scanning all active niches (default: true).",
    )
    sched_p.add_argument(
        "--digest-limit",
        type=int,
        default=10,
        help="Maximum digest cards to send after scheduled sweep (default: 10).",
    )
    sched_p.add_argument(
        "--rate-limit-seconds",
        type=float,
        default=DEFAULT_RATE_LIMIT_SECONDS,
        help="Delay in seconds between outbound Telegram cards (default: 1.1).",
    )
    sched_p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_NICHES_CONFIG_PATH,
        help="Niches YAML used to seed offline repository in fixture mode without Postgres.",
    )
    sched_p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="Directory containing fixtures for fixture mode.",
    )
    sched_p.add_argument(
        "--reference-time",
        type=str,
        default=None,
        help="Optional UTC ISO-8601 reference timestamp for deterministic runs.",
    )

    # bot
    bot_p = subparsers.add_parser(
        "bot",
        help="Start local long-polling Telegram bot for interactive commands & feedback.",
    )
    bot_p.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="live",
        help="Scraper mode used by on-demand /scan commands (default: live).",
    )
    bot_p.add_argument(
        "--poll-timeout",
        type=int,
        default=30,
        help="Long-polling timeout in seconds for getUpdates (default: 30).",
    )
    bot_p.add_argument(
        "--max-pass2",
        type=int,
        default=10,
        help="Hard Pass-2 creator cap for on-demand /scan commands (default: 10).",
    )
    bot_p.add_argument(
        "--digest-limit",
        type=int,
        default=10,
        help="Maximum digest cards sent after an on-demand /scan (default: 10).",
    )
    bot_p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_NICHES_CONFIG_PATH,
        help="Niches YAML used in fixture mode without Postgres.",
    )
    bot_p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="Fixtures directory used in fixture mode.",
    )
    return parser


def _cmd_migrate(args: argparse.Namespace) -> int:
    with open_connection() as conn:
        applied = apply_migrations(conn, migrations_dir=args.migrations_dir)
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Schema is up to date; no new migrations applied.")
    return 0


def _cmd_seed(args: argparse.Namespace, *, repo: Repository | None = None) -> int:
    deactivate_missing = bool(getattr(args, "deactivate_missing", False))
    if repo is not None:
        summary = seed_niches_from_yaml(
            repo,
            args.config,
            deactivate_missing=deactivate_missing,
        )
        msg = (
            f"Seeded {summary.niches_upserted} niches and "
            f"{summary.watch_targets_upserted} watch targets "
            f"({', '.join(summary.niche_slugs)})."
        )
        if deactivate_missing:
            msg += (
                f" Deactivated {summary.niches_deactivated} stale niches and "
                f"{summary.watch_targets_deactivated} stale watch targets."
            )
        print(msg)
        return 0

    conn = connect_postgres()
    try:
        pg_repo = PostgresRepository(conn, connection_factory=connect_postgres)
        summary = seed_niches_from_yaml(
            pg_repo,
            args.config,
            deactivate_missing=deactivate_missing,
        )
        conn.commit()
    finally:
        conn.close()

    msg = (
        f"Seeded {summary.niches_upserted} niches and "
        f"{summary.watch_targets_upserted} watch targets "
        f"({', '.join(summary.niche_slugs)})."
    )
    if deactivate_missing:
        msg += (
            f" Deactivated {summary.niches_deactivated} stale niches and "
            f"{summary.watch_targets_deactivated} stale watch targets."
        )
    print(msg)
    return 0


def _cmd_scan(
    args: argparse.Namespace,
    *,
    repo: Repository | None = None,
    adapter: ScraperAdapter | None = None,
    media_extractor: MediaExtractor | None = None,
    llm_client: MultimodalLLMClient | None = None,
) -> int:
    settings = get_settings()
    ref_utc = _parse_reference_time(args.reference_time)
    mode: Literal["fixture", "live"] = args.mode

    owned_conn = None
    active_repo = repo
    if active_repo is None:
        if mode == "live" or settings.database_url:
            owned_conn = connect_postgres()
            active_repo = PostgresRepository(
                owned_conn,
                connection_factory=connect_postgres,
            )
        else:
            mem_repo = InMemoryRepository()
            seed_niches_from_yaml(mem_repo, args.config)
            active_repo = mem_repo

    try:
        active_adapter = adapter
        if active_adapter is None:
            if mode == "fixture":
                active_adapter = FixtureScraperAdapter(
                    tiktok_fixture_path=args.fixtures_dir / "tiktok_sample.json",
                    instagram_fixture_path=args.fixtures_dir / "instagram_sample.json",
                    reference_time=ref_utc,
                )
            else:
                active_adapter = ApifyScraperAdapter(
                    max_candidates=args.max_candidates,
                    max_creators_pass2=args.max_pass2,
                    creator_cache_hours=settings.creator_cache_hours,
                    repo=active_repo,
                )

        report, _, _ = execute_scan_funnel(
            mode=mode,
            niche_slug=args.niche,
            repo=active_repo,
            adapter=active_adapter,
            max_candidates=args.max_candidates,
            max_pass2=args.max_pass2,
            creator_cache_hours=settings.creator_cache_hours,
            analyze=bool(args.analyze),
            reference_time=ref_utc,
            media_extractor=media_extractor,
            llm_client=llm_client,
        )
        if owned_conn is not None:
            owned_conn.commit()
    finally:
        if owned_conn is not None:
            owned_conn.close()

    print(f"Scan Funnel [mode={report.mode} niche={report.niche_slug}]:")
    print(report.format_line())
    print(
        f"Pass-1 filters: dropped_views={report.pass1_dropped_views}, "
        f"dropped_recency={report.pass1_dropped_recency}, "
        f"skipped_non_video={report.skipped_non_video}, "
        f"skipped_slideshows={report.skipped_slideshows}"
    )
    print(
        f"Pass-2 guardrails: cached_skipped={report.pass2_cached_skipped}, "
        f"capped_skipped={report.pass2_capped}, "
        f"failed_skipped={report.pass2_failed}"
    )
    print(
        f"Pass-2 scoring filters: below_follower_min={report.pass2_rejected_follower_min}, "
        f"above_follower_max={report.pass2_rejected_follower_max}, "
        f"ad_suspect={report.pass2_ad_suspect}, "
        f"below_arbitrage_ratio={report.pass2_below_arbitrage_ratio}"
    )
    return 0


def _resolve_telegram_target(
    *,
    telegram_client: TelegramClient | None,
    chat_id: int | str | None,
) -> tuple[TelegramClient, bool, int | str]:
    settings = get_settings()
    resolved_chat = chat_id if chat_id is not None else settings.telegram_chat_id
    if not resolved_chat:
        raise RuntimeError(
            "TELEGRAM_CHAT_ID must be set in environment/.env to send Telegram alerts."
        )
    if telegram_client is not None:
        return telegram_client, False, resolved_chat
    if not settings.telegram_bot_token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN must be set in environment/.env to send Telegram alerts."
        )
    return TelegramClient(settings.telegram_bot_token), True, resolved_chat


def _cmd_digest(
    args: argparse.Namespace,
    *,
    repo: Repository | None = None,
    telegram_client: TelegramClient | None = None,
    chat_id: int | str | None = None,
) -> int:
    owned_conn = None
    active_repo = repo
    if active_repo is None:
        owned_conn = connect_postgres()
        active_repo = PostgresRepository(
            owned_conn,
            connection_factory=connect_postgres,
        )

    client, owns_client, target_chat_id = _resolve_telegram_target(
        telegram_client=telegram_client,
        chat_id=chat_id,
    )

    async def _run() -> Any:
        try:
            return await dispatch_digest(
                active_repo,
                client,
                chat_id=target_chat_id,
                limit=args.limit,
                rate_limit_seconds=args.rate_limit_seconds,
            )
        finally:
            if owns_client:
                await client.aclose()

    try:
        summary = asyncio.run(_run())
        if owned_conn is not None:
            owned_conn.commit()
    finally:
        if owned_conn is not None:
            owned_conn.close()

    print(
        f"Digest summary: attempted={summary.attempted} "
        f"sent={summary.sent} failed={summary.failed}"
    )
    return 0 if summary.failed == 0 else 1


def _cmd_run_scheduled(
    args: argparse.Namespace,
    *,
    repo: Repository | None = None,
    adapter: ScraperAdapter | None = None,
    media_extractor: MediaExtractor | None = None,
    llm_client: MultimodalLLMClient | None = None,
    telegram_client: TelegramClient | None = None,
    chat_id: int | str | None = None,
) -> int:
    settings = get_settings()
    ref_utc = _parse_reference_time(args.reference_time)
    mode: Literal["fixture", "live"] = args.mode

    owned_conn = None
    active_repo = repo
    if active_repo is None:
        if mode == "live" or settings.database_url:
            owned_conn = connect_postgres()
            active_repo = PostgresRepository(
                owned_conn,
                connection_factory=connect_postgres,
            )
        else:
            mem_repo = InMemoryRepository()
            seed_niches_from_yaml(mem_repo, args.config)
            active_repo = mem_repo

    try:
        active_niches = active_repo.list_active_niches()
        if not active_niches:
            print("No active niches configured; nothing to scan.")
            return 0

        for niche in active_niches:
            active_adapter = adapter
            if active_adapter is None:
                if mode == "fixture":
                    active_adapter = FixtureScraperAdapter(
                        tiktok_fixture_path=args.fixtures_dir / "tiktok_sample.json",
                        instagram_fixture_path=args.fixtures_dir / "instagram_sample.json",
                        reference_time=ref_utc,
                    )
                else:
                    active_adapter = ApifyScraperAdapter(
                        max_candidates=args.max_candidates,
                        max_creators_pass2=args.max_pass2,
                        creator_cache_hours=settings.creator_cache_hours,
                        repo=active_repo,
                    )

            report, _, _ = execute_scan_funnel(
                mode=mode,
                niche_slug=niche.slug,
                repo=active_repo,
                adapter=active_adapter,
                max_candidates=args.max_candidates,
                max_pass2=args.max_pass2,
                creator_cache_hours=settings.creator_cache_hours,
                analyze=bool(args.analyze),
                trigger_type=TriggerType.SCHEDULED,
                reference_time=ref_utc,
                media_extractor=media_extractor,
                llm_client=llm_client,
            )
            print(f"Scheduled Funnel [mode={report.mode} niche={report.niche_slug}]:")
            print(report.format_line())
            if owned_conn is not None:
                owned_conn.commit()

        if args.digest:
            client, owns_client, target_chat_id = _resolve_telegram_target(
                telegram_client=telegram_client,
                chat_id=chat_id,
            )

            async def _dispatch() -> Any:
                try:
                    return await dispatch_digest(
                        active_repo,
                        client,
                        chat_id=target_chat_id,
                        limit=args.digest_limit,
                        rate_limit_seconds=args.rate_limit_seconds,
                    )
                finally:
                    if owns_client:
                        await client.aclose()

            digest_summary = asyncio.run(_dispatch())
            if owned_conn is not None:
                owned_conn.commit()
            print(
                f"Digest summary: attempted={digest_summary.attempted} "
                f"sent={digest_summary.sent} failed={digest_summary.failed}"
            )
            if digest_summary.failed > 0:
                return 1
    finally:
        if owned_conn is not None:
            owned_conn.close()

    return 0


def _cmd_bot(
    args: argparse.Namespace,
    *,
    repo: Repository | None = None,
    adapter: ScraperAdapter | None = None,
    media_extractor: MediaExtractor | None = None,
    llm_client: MultimodalLLMClient | None = None,
    telegram_client: TelegramClient | None = None,
    chat_id: int | str | None = None,
) -> int:
    settings = get_settings()
    allowed_user_ids = settings.parsed_allowed_user_ids()
    if not allowed_user_ids:
        raise RuntimeError(
            "TELEGRAM_ALLOWED_USER_IDS must list at least one authorized Telegram user ID."
        )

    owned_conn = None
    active_repo = repo
    if active_repo is None:
        if args.mode == "live" or settings.database_url:
            def _connect_bot_postgres() -> Any:
                conn = connect_postgres()
                conn.autocommit = True
                return conn

            owned_conn = _connect_bot_postgres()
            active_repo = PostgresRepository(
                owned_conn,
                connection_factory=_connect_bot_postgres,
            )
        else:
            mem_repo = InMemoryRepository()
            seed_niches_from_yaml(mem_repo, args.config)
            active_repo = mem_repo

    owns_client = telegram_client is None
    if telegram_client is None:
        if not settings.telegram_bot_token:
            raise RuntimeError(
                "TELEGRAM_BOT_TOKEN must be set in environment/.env to run the bot."
            )
        active_client = TelegramClient(settings.telegram_bot_token)
    else:
        active_client = telegram_client

    def _commit() -> None:
        if owned_conn is not None and not owned_conn.autocommit:
            owned_conn.commit()

    async def _scan_runner(
        niche_slug: str,
        max_candidates: int,
        max_pass2: int,
    ) -> str:
        def _sync_scan() -> str:
            active_adapter = adapter
            if active_adapter is None:
                if args.mode == "fixture":
                    active_adapter = FixtureScraperAdapter(
                        tiktok_fixture_path=args.fixtures_dir / "tiktok_sample.json",
                        instagram_fixture_path=args.fixtures_dir / "instagram_sample.json",
                    )
                else:
                    active_adapter = ApifyScraperAdapter(
                        max_candidates=max_candidates,
                        max_creators_pass2=max_pass2,
                        creator_cache_hours=settings.creator_cache_hours,
                        repo=active_repo,
                    )
            report, _, _ = execute_scan_funnel(
                mode=args.mode,
                niche_slug=niche_slug,
                repo=active_repo,
                adapter=active_adapter,
                max_candidates=max_candidates,
                max_pass2=max_pass2,
                creator_cache_hours=settings.creator_cache_hours,
                analyze=True,
                trigger_type=TriggerType.MANUAL,
                media_extractor=media_extractor,
                llm_client=llm_client,
            )
            _commit()
            return report.format_line()

        return await asyncio.to_thread(_sync_scan)

    handler = BotHandler(
        repo=active_repo,
        telegram_client=active_client,
        allowed_user_ids=allowed_user_ids,
        default_chat_id=chat_id if chat_id is not None else settings.telegram_chat_id,
        scan_runner=_scan_runner,
        max_pass2=args.max_pass2,
        digest_limit=args.digest_limit,
        commit_fn=_commit,
    )

    async def _run_loop() -> None:
        try:
            print(
                f"Starting Telegram bot long-polling (mode={args.mode}, "
                f"allowed_users={len(allowed_user_ids)})..."
            )
            await handler.run_polling(poll_timeout=args.poll_timeout)
        finally:
            if owns_client:
                await active_client.aclose()

    try:
        asyncio.run(_run_loop())
    except KeyboardInterrupt:
        print("Telegram bot stopped.")
    finally:
        if owned_conn is not None:
            owned_conn.close()

    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    repo: Repository | None = None,
    adapter: ScraperAdapter | None = None,
    media_extractor: MediaExtractor | None = None,
    llm_client: MultimodalLLMClient | None = None,
    telegram_client: TelegramClient | None = None,
    chat_id: int | str | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "migrate":
        return _cmd_migrate(args)
    if args.command == "seed":
        return _cmd_seed(args, repo=repo)
    if args.command == "scan":
        return _cmd_scan(
            args,
            repo=repo,
            adapter=adapter,
            media_extractor=media_extractor,
            llm_client=llm_client,
        )
    if args.command == "digest":
        return _cmd_digest(
            args,
            repo=repo,
            telegram_client=telegram_client,
            chat_id=chat_id,
        )
    if args.command == "run-scheduled":
        return _cmd_run_scheduled(
            args,
            repo=repo,
            adapter=adapter,
            media_extractor=media_extractor,
            llm_client=llm_client,
            telegram_client=telegram_client,
            chat_id=chat_id,
        )
    if args.command == "bot":
        return _cmd_bot(
            args,
            repo=repo,
            adapter=adapter,
            media_extractor=media_extractor,
            llm_client=llm_client,
            telegram_client=telegram_client,
            chat_id=chat_id,
        )
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
