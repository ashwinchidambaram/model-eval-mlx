"""SQLite database helpers: connection management, migrations, checkpointing."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import aiosqlite

logger = logging.getLogger(__name__)

_MIGRATIONS_DIR = Path(__file__).parent / "migrations"


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

async def _configure_connection(conn: aiosqlite.Connection) -> None:
    """Apply pragmas that improve SQLite performance and reliability."""
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA busy_timeout = 5000")
    await conn.execute("PRAGMA foreign_keys = ON")
    await conn.execute("PRAGMA synchronous = NORMAL")


@asynccontextmanager
async def open_db(db_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    """Open a write connection with WAL mode and foreign keys enabled.

    Usage::

        async with open_db(settings.db_path) as db:
            await db.execute(...)
    """
    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    try:
        await _configure_connection(conn)
        yield conn
    finally:
        await conn.close()


async def get_read_connection(db_path: Path) -> aiosqlite.Connection:
    """Return a *separate* read-only connection for SSE / status queries.

    The caller is responsible for closing the connection when done.
    """
    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    await _configure_connection(conn)
    # query_only prevents accidental writes on this connection
    await conn.execute("PRAGMA query_only = ON")
    return conn


# ---------------------------------------------------------------------------
# Migration runner
# ---------------------------------------------------------------------------

async def _current_schema_version(conn: aiosqlite.Connection) -> int:
    """Return the highest applied migration version, or 0 if none."""
    # Check whether the schema_version table exists at all
    cursor = await conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
    )
    row = await cursor.fetchone()
    if row is None:
        return 0

    cursor = await conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version")
    row = await cursor.fetchone()
    return int(row[0]) if row else 0


def _discover_migrations() -> list[tuple[int, Path]]:
    """Scan the migrations directory and return ``(version, path)`` pairs sorted ascending."""
    migrations: list[tuple[int, Path]] = []
    if not _MIGRATIONS_DIR.is_dir():
        return migrations

    for sql_file in sorted(_MIGRATIONS_DIR.glob("*.sql")):
        # Expect filenames like 001_initial.sql  ->  version = 1
        try:
            version = int(sql_file.stem.split("_", 1)[0])
        except (ValueError, IndexError):
            logger.warning("Skipping migration file with unexpected name: %s", sql_file.name)
            continue
        migrations.append((version, sql_file))

    return migrations


async def run_migrations(conn: aiosqlite.Connection) -> int:
    """Apply any pending SQL migrations and return the new schema version.

    Migrations are plain ``.sql`` files in the ``migrations/`` package directory.
    Each file is executed inside a transaction; its version number is extracted
    from the filename prefix (e.g. ``001_initial.sql`` -> version 1).
    """
    current = await _current_schema_version(conn)
    migrations = _discover_migrations()
    applied = 0

    for version, path in migrations:
        if version <= current:
            continue
        logger.info("Applying migration %03d from %s", version, path.name)
        sql = path.read_text(encoding="utf-8")
        await conn.executescript(sql)
        await conn.commit()
        applied += 1
        logger.info("Migration %03d applied successfully", version)

    new_version = await _current_schema_version(conn)
    if applied:
        logger.info("Database at schema version %d (%d migration(s) applied)", new_version, applied)
    else:
        logger.debug("Database already at schema version %d – nothing to apply", new_version)
    return new_version


# ---------------------------------------------------------------------------
# Maintenance
# ---------------------------------------------------------------------------

async def checkpoint(conn: aiosqlite.Connection) -> None:
    """Run a WAL checkpoint to merge the WAL into the main database file.

    Call this after a benchmark run completes so readers see consolidated data.
    """
    await conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    logger.debug("WAL checkpoint completed")
