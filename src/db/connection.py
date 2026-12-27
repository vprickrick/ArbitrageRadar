"""Resilient PostgreSQL connection and retry helpers using psycopg v3."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

import psycopg

from src.config import get_settings

logger = logging.getLogger(__name__)

MIN_POSTGRES_CONNECT_TIMEOUT_SECONDS = 15
TRANSIENT_PG_SQLSTATES = frozenset(
    {
        "57P01",  # admin_shutdown
        "08006",  # connection_failure
        "08003",  # connection_does_not_exist
    }
)

_T = TypeVar("_T")


def _extract_sqlstate(exc: BaseException | None) -> str | None:
    visited: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in visited:
        visited.add(id(curr))
        sqlstate = getattr(curr, "sqlstate", None)
        if isinstance(sqlstate, str) and sqlstate:
            return sqlstate
        curr = curr.__cause__ or curr.__context__
    return None


def is_transient_pg_error(exc: BaseException) -> bool:
    """Return True for transient Postgres disconnect/shutdown SQLSTATEs (`57P01`, `08006`, `08003`)."""
    sqlstate = _extract_sqlstate(exc)
    if sqlstate in TRANSIENT_PG_SQLSTATES:
        return True
    if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "57p01",
                "08006",
                "08003",
                "connection is closed",
                "server closed the connection unexpectedly",
                "terminating connection",
                "connection reset",
                "broken pipe",
            )
        )
    return False


def run_with_pg_retry(
    operation: Callable[[], _T],
    *,
    max_retries: int = 3,
    backoff_base_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException], None] | None = None,
) -> _T:
    """Execute `operation` with exponential backoff on transient PostgreSQL connection errors."""
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if not is_transient_pg_error(exc) or attempt >= max_retries:
                raise
            delay = backoff_base_seconds * (2**attempt)
            attempt += 1
            logger.warning(
                "Transient PostgreSQL error (%s); retry %d/%d in %.2fs",
                _extract_sqlstate(exc) or type(exc).__name__,
                attempt,
                max_retries,
                delay,
            )
            sleep_fn(delay)
            if on_retry is not None:
                on_retry(attempt, exc)


def connect_postgres(
    database_url: str | None = None,
    *,
    connect_timeout: int | None = None,
    max_retries: int = 3,
    backoff_base_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> psycopg.Connection:
    """Open a resilient psycopg connection enforcing `connect_timeout >= 15s`."""
    settings = get_settings()
    url = database_url or settings.database_url
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Set DATABASE_URL in .env or pass database_url."
        )
    effective_timeout = max(
        connect_timeout if connect_timeout is not None else settings.postgres_connect_timeout,
        MIN_POSTGRES_CONNECT_TIMEOUT_SECONDS,
    )
    return run_with_pg_retry(
        lambda: psycopg.connect(url, connect_timeout=effective_timeout),
        max_retries=max_retries,
        backoff_base_seconds=backoff_base_seconds,
        sleep_fn=sleep_fn,
    )


@contextmanager
def open_connection(
    database_url: str | None = None,
    *,
    connect_timeout: int | None = None,
) -> Iterator[psycopg.Connection]:
    """Context manager opening a psycopg connection with >=15s connect timeout."""
    conn = connect_postgres(database_url, connect_timeout=connect_timeout)
    try:
        yield conn
    finally:
        conn.close()
