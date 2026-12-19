"""Add anonymous sessions, owned-query indexes, and recoverable job metadata."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
JOB_TABLES = ("analysis_results", "robustness_results")


def upgrade() -> None:
    op.create_table(
        "anonymous_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(32), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_anonymous_sessions_user_id", "anonymous_sessions", ["user_id"])
    op.create_index("ix_anonymous_sessions_expires_at", "anonymous_sessions", ["expires_at"])
    op.create_index("ix_audio_files_user_created", "audio_files", ["user_id", "created_at"])
    op.create_index("ix_audio_files_retention", "audio_files", ["retain_until"])
    for table in JOB_TABLES:
        for column in (
            sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("started_at", sa.DateTime(timezone=True)),
            sa.Column("available_at", sa.DateTime(timezone=True)),
            sa.Column("lease_token", sa.String(32)),
            sa.Column("lease_until", sa.DateTime(timezone=True)),
            sa.Column("deadline", sa.DateTime(timezone=True)),
            sa.Column("spec", sa.JSON()),
            sa.Column("request_key", sa.String(64)),
            sa.Column("request_hash", sa.String(64)),
            sa.Column("error_code", sa.String(48)),
        ):
            op.add_column(table, column)
        op.create_index(f"ix_{table}_claim", table, ["status", "available_at", "lease_until"])
        op.create_index(f"ix_{table}_audio_id", table, ["audio_id"])
        op.create_index(f"ux_{table}_request_key", table, ["request_key"], unique=True)
        # The previous revision could not identify a worker for a running job.
        op.execute(sa.text(
            f"UPDATE {table} SET status = 'failed', error = 'Analysis was interrupted by an upgrade.', "
            "error_code = 'legacy_job' WHERE status IN ('queued', 'running')"
        ))
    op.add_column("robustness_results", sa.Column("finished_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    raise RuntimeError("Stop both services and restore the pre-upgrade database and storage backup.")
