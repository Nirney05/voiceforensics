"""Controlled Alembic upgrade for SQLite and PostgreSQL."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text


def ensure_schema(engine: Engine, *, upgrade: bool) -> None:
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    with engine.begin() as connection:
        if upgrade and connection.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": int.from_bytes(b"vfschema", "big")})
        cfg.attributes["connection"] = connection
        if upgrade:
            command.upgrade(cfg, "head")
        elif MigrationContext.configure(connection).get_current_revision() != ScriptDirectory.from_config(cfg).get_current_head():
            raise RuntimeError("Database schema needs an upgrade. Run vf migrate before starting services.")
