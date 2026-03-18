"""Tests for database helpers: migrations, connections, checkpointing."""

import pytest
import aiosqlite

from mlx_model_eval.database import (
    open_db,
    get_read_connection,
    run_migrations,
    checkpoint,
)


class TestOpenDB:
    async def test_open_db_creates_file(self, tmp_path):
        db_path = tmp_path / "test_open.db"
        async with open_db(db_path) as conn:
            assert conn is not None
            # Verify WAL mode is set
            cursor = await conn.execute("PRAGMA journal_mode")
            row = await cursor.fetchone()
            assert row[0].lower() == "wal"

    async def test_open_db_foreign_keys_enabled(self, tmp_path):
        db_path = tmp_path / "test_fk.db"
        async with open_db(db_path) as conn:
            cursor = await conn.execute("PRAGMA foreign_keys")
            row = await cursor.fetchone()
            assert row[0] == 1


class TestReadConnection:
    async def test_read_connection_is_readonly(self, tmp_path):
        db_path = tmp_path / "test_readonly.db"
        # First create the database
        async with open_db(db_path) as conn:
            await conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
            await conn.commit()

        # Open read-only connection
        read_conn = await get_read_connection(db_path)
        try:
            # Reading should work
            cursor = await read_conn.execute("SELECT * FROM test")
            rows = await cursor.fetchall()
            assert isinstance(rows, list)

            # Writing should fail (query_only = ON)
            with pytest.raises(aiosqlite.OperationalError):
                await read_conn.execute(
                    "INSERT INTO test (id) VALUES (1)"
                )
        finally:
            await read_conn.close()


class TestMigrations:
    async def test_migrations_apply(self, tmp_path):
        db_path = tmp_path / "test_migrations.db"
        async with open_db(db_path) as conn:
            version = await run_migrations(conn)
            assert version >= 1

    async def test_migrations_idempotent(self, tmp_path):
        db_path = tmp_path / "test_idempotent.db"
        async with open_db(db_path) as conn:
            v1 = await run_migrations(conn)
            v2 = await run_migrations(conn)
            assert v1 == v2

    async def test_required_tables_exist(self, tmp_path):
        db_path = tmp_path / "test_tables.db"
        async with open_db(db_path) as conn:
            await run_migrations(conn)

            # Check for required tables
            cursor = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            rows = await cursor.fetchall()
            table_names = {row[0] for row in rows}

            expected_tables = {
                "schema_version",
                "benchmark_runs",
                "benchmark_results",
                "quality_scores",
                "run_scores",
                "hardware_profiles",
                "settings",
            }
            for table in expected_tables:
                assert table in table_names, f"Missing table: {table}"


class TestCheckpoint:
    async def test_checkpoint_runs(self, tmp_path):
        db_path = tmp_path / "test_ckpt.db"
        async with open_db(db_path) as conn:
            await run_migrations(conn)
            # Should not raise
            await checkpoint(conn)


class TestConfigModule:
    def test_default_settings(self):
        from mlx_model_eval.config import Settings

        settings = Settings()
        assert settings.mlx_model_cache_dir == "~/.cache/huggingface/hub"
        assert settings.port == 8000
        assert settings.default_max_tokens == 512
        assert settings.default_temperature == 0.0
        assert settings.quality_weight + settings.performance_weight == 1.0
