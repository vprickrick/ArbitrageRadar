"""Versioned, idempotent SQL migration runner for `migrations/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def list_migration_files(migrations_dir: Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return all `.sql` migration files sorted lexically by filename."""
    return sorted(p for p in migrations_dir.glob("*.sql") if p.is_file())


def apply_migrations(
    conn: Any,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> list[str]:
    """Apply all SQL migrations transactionally and record applied versions.

    Returns the list of migration filenames applied during this call (already-applied
    versions are skipped, while `001_init.sql` itself is also safe to re-execute).
    """
    migration_files = list_migration_files(migrations_dir)
    applied_now: list[str] = []

    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version text PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now()
            );
            """
        )
        cur.execute("SELECT version FROM schema_migrations;")
        already_applied = {row[0] for row in cur.fetchall()}

    for sql_file in migration_files:
        version = sql_file.name
        if version in already_applied:
            continue
        sql_text = sql_file.read_text(encoding="utf-8")
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(sql_text)
                cur.execute(
                    """
                    INSERT INTO schema_migrations (version)
                    VALUES (%s)
                    ON CONFLICT (version) DO NOTHING;
                    """,
                    (version,),
                )
        applied_now.append(version)

    conn.commit()
    return applied_now


def main() -> None:
    """CLI entrypoint: `python -m src.db.migrate`."""
    from src.db.connection import open_connection

    with open_connection() as conn:
        applied = apply_migrations(conn)
        if applied:
            print(f"Applied migrations: {', '.join(applied)}")
        else:
            print("Schema is up to date; no new migrations applied.")


if __name__ == "__main__":
    main()
