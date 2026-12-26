"""Add encrypted audio storage inside the database, for hosts without a shared disk."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    op.create_table(
        "audio_blobs",
        sa.Column("key", sa.String(32), primary_key=True),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_audio_blobs_created_at", "audio_blobs", ["created_at"])


def downgrade() -> None:
    raise RuntimeError("Restore the pre-upgrade backup to remove this revision.")
