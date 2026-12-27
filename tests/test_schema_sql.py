"""Offline DDL verification and optional live PostgreSQL migration tests."""

from __future__ import annotations

import re

import pytest

from src.config import get_settings
from src.db.migrate import apply_migrations, list_migration_files
from tests.conftest import MIGRATIONS_DIR


def test_migration_001_exists_and_contains_all_required_tables_and_constraints() -> None:
    files = list_migration_files(MIGRATIONS_DIR)
    assert [f.name for f in files] == [
        "001_init.sql",
        "002_analyzer_metadata.sql",
        "003_media_urls.sql",
        "004_feedback_and_alerts.sql",
    ]

    sql = files[0].read_text(encoding="utf-8")
    sql_lower = sql.lower()

    required_tables = [
        "niches",
        "watch_targets",
        "creators",
        "formats",
        "videos",
        "format_snapshots",
        "scan_runs",
    ]
    for table in required_tables:
        assert re.search(rf"create\s+table\s+if\s+not\s+exists\s+{table}\b", sql_lower), (
            f"Missing idempotent table definition for {table}"
        )

    # Composite unique constraints required by spec and db-and-scoring.md
    assert "unique (platform, creator_id)" in sql_lower
    assert "unique (platform, video_id)" in sql_lower
    assert "unique (format_id, niche_id, snapshot_date)" in sql_lower

    # Required enums / CHECK values
    for enum_value in (
        "'target', 'donor'",
        "'tiktok', 'instagram', 'youtube_shorts'",
        "'keyword', 'hashtag', 'sound', 'creator'",
        "'low', 'medium', 'high', 'unknown'",
        "'unverified', 'early_arbitrage', 'peaking', 'saturated'",
        "'play1_outexecute', 'play2_port', 'play3_scale'",
        "'candidate', 'outlier', 'analyzed', 'approved', 'noise'",
        "'scheduled', 'manual'",
    ):
        assert enum_value in sql_lower, f"Missing CHECK constraint values: {enum_value}"

    # Foreign key indexes exist for every FK column
    for index_name in (
        "idx_watch_targets_niche_id",
        "idx_videos_creator_fk",
        "idx_videos_niche_id",
        "idx_videos_format_id",
        "idx_format_snapshots_niche_date",
        "idx_scan_runs_niche_id",
    ):
        assert index_name in sql_lower, f"Missing FK index: {index_name}"


def test_migration_002_analyzer_metadata_is_idempotent_with_partial_indexes() -> None:
    sql_002 = (MIGRATIONS_DIR / "002_analyzer_metadata.sql").read_text(encoding="utf-8").lower()
    assert "add column if not exists is_one_off_luck" in sql_002
    assert "add column if not exists analysis_payload jsonb" in sql_002
    assert "add column if not exists analyzed_at timestamptz" in sql_002
    assert "idx_videos_outlier_queue" in sql_002
    assert "where status = 'outlier' and is_ad_suspect = false" in sql_002
    assert "idx_videos_format_niche_analyzed_posted" in sql_002


def test_migration_003_media_urls_is_idempotent() -> None:
    sql_003 = (MIGRATIONS_DIR / "003_media_urls.sql").read_text(encoding="utf-8").lower()
    assert "add column if not exists media_url text" in sql_003
    assert "add column if not exists subtitle_url text" in sql_003


def test_migration_004_feedback_and_alerts_is_idempotent_with_partial_index() -> None:
    sql_004 = (
        (MIGRATIONS_DIR / "004_feedback_and_alerts.sql")
        .read_text(encoding="utf-8")
        .lower()
    )
    assert "add column if not exists alerted_at timestamptz" in sql_004
    assert "add column if not exists telegram_message_id bigint" in sql_004
    assert "add column if not exists watch_target_id bigint" in sql_004
    assert "add column if not exists noise_count integer" in sql_004
    assert "add column if not exists approved_count integer" in sql_004
    assert "idx_videos_alert_queue" in sql_004
    assert "status = 'analyzed'" in sql_004
    assert "is_ad_suspect = false" in sql_004
    assert "is_one_off_luck = false" in sql_004
    assert "alerted_at is null" in sql_004
    assert re.search(r"create\s+table\s+if\s+not\s+exists\s+feedback_events\b", sql_004)
    assert "'approve', 'noise', 'mute_target'" in sql_004
    assert "idx_feedback_events_video_id" in sql_004
    assert "idx_feedback_events_watch_target_id" in sql_004


@pytest.mark.skipif(
    not get_settings().database_url,
    reason="Set DATABASE_URL (in env or .env) to run live PostgreSQL migration verification",
)
def test_live_postgres_migration_is_idempotent() -> None:
    from src.db.connection import open_connection

    with open_connection() as conn:
        apply_migrations(conn, MIGRATIONS_DIR)
        # Re-running apply_migrations and raw 001_init.sql must both succeed cleanly
        second = apply_migrations(conn, MIGRATIONS_DIR)
        assert second == []
        for migration_file in list_migration_files(MIGRATIONS_DIR):
            raw_sql = migration_file.read_text(encoding="utf-8")
            with conn.cursor() as cur:
                cur.execute(raw_sql)
        conn.commit()
