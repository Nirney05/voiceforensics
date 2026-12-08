"""Adopt the archive schema or create it on an empty database."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    if "model_registry" not in existing:
        op.create_table('model_registry',
        sa.Column('name', sa.String(length=64), nullable=False),
        sa.Column('version', sa.String(length=64), nullable=False),
        sa.Column('architecture', sa.String(length=32), nullable=False),
        sa.Column('checkpoint_sha256', sa.String(length=64), nullable=False),
        sa.Column('calibration', sa.JSON(), nullable=False),
        sa.Column('thresholds', sa.JSON(), nullable=False),
        sa.Column('val_metrics', sa.JSON(), nullable=False),
        sa.Column('primary', sa.Boolean(), nullable=False),
        sa.Column('trained_on', sa.String(length=128), nullable=False),
        sa.Column('note', sa.Text(), nullable=False),
        sa.Column('loaded_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('name')
        )
    if "users" not in existing:
        op.create_table('users',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id')
        )
    if "audio_files" not in existing:
        op.create_table('audio_files',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('user_id', sa.String(length=32), nullable=True),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('format', sa.String(length=8), nullable=False),
        sa.Column('duration_s', sa.Float(), nullable=False),
        sa.Column('sample_rate', sa.Integer(), nullable=False),
        sa.Column('channels', sa.Integer(), nullable=False),
        sa.Column('size_bytes', sa.Integer(), nullable=False),
        sa.Column('consent', sa.Boolean(), nullable=False),
        sa.Column('storage_key', sa.String(length=128), nullable=True),
        sa.Column('quality', sa.JSON(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('retain_until', sa.DateTime(timezone=True), nullable=False),
        sa.Column('deleted_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
        sa.PrimaryKeyConstraint('id')
        )
    if "analysis_results" not in existing:
        op.create_table('analysis_results',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('audio_id', sa.String(length=32), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('requested_models', sa.JSON(), nullable=False),
        sa.Column('explain', sa.Boolean(), nullable=False),
        sa.Column('assessment', sa.String(length=32), nullable=True),
        sa.Column('calibrated_score', sa.Float(), nullable=True),
        sa.Column('result', sa.JSON(), nullable=False),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('processing_ms', sa.Float(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['audio_id'], ['audio_files.id'], ),
        sa.PrimaryKeyConstraint('id')
        )
    if "robustness_results" not in existing:
        op.create_table('robustness_results',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('audio_id', sa.String(length=32), nullable=False),
        sa.Column('model_name', sa.String(length=64), nullable=False),
        sa.Column('transform', sa.String(length=32), nullable=False),
        sa.Column('param', sa.String(length=32), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('result', sa.JSON(), nullable=False),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['audio_id'], ['audio_files.id'], ),
        sa.PrimaryKeyConstraint('id')
        )
    if "segment_results" not in existing:
        op.create_table('segment_results',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('analysis_id', sa.String(length=32), nullable=False),
        sa.Column('model_name', sa.String(length=64), nullable=False),
        sa.Column('index', sa.Integer(), nullable=False),
        sa.Column('start_s', sa.Float(), nullable=False),
        sa.Column('end_s', sa.Float(), nullable=False),
        sa.Column('p_synthetic', sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(['analysis_id'], ['analysis_results.id'], ),
        sa.PrimaryKeyConstraint('id')
        )


def downgrade() -> None:
    raise RuntimeError("Restore the baseline backup to remove this revision.")
