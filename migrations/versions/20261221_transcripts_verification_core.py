"""transcripts, verification, core memory, access counts and optimistic versions

Revision ID: 2f8e6a1c9d47
Revises: 7c5b3e8d2a41
Create Date: 2026-12-21 00:00:00.000000

"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = "2f8e6a1c9d47"
down_revision = "7c5b3e8d2a41"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("memories", sa.Column("access_count", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("memories", sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("memories", sa.Column("evidence", sa.Text(), nullable=True))
    op.add_column("memories", sa.Column("core", sa.Boolean(), nullable=False, server_default="false"))
    op.add_column("memories", sa.Column("version", sa.Integer(), nullable=False, server_default="1"))

    op.create_table(
        "transcript_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("namespace", sa.String(length=255), nullable=False),
        sa.Column("repository_id", sa.String(length=255), nullable=True),
        sa.Column("session_id", sa.String(length=255), nullable=False),
        sa.Column("agent_id", sa.String(length=255), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("is_error", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "search",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', coalesce(name, '') || ' ' || content)", persisted=True),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("namespace", "session_id", "seq", name="uq_transcript_session_seq"),
    )
    op.create_index(
        "idx_transcript_repository_created",
        "transcript_events",
        ["namespace", "repository_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "idx_transcript_search", "transcript_events", ["search"], unique=False, postgresql_using="gin"
    )


def downgrade() -> None:
    op.drop_index("idx_transcript_search", table_name="transcript_events", postgresql_using="gin")
    op.drop_index("idx_transcript_repository_created", table_name="transcript_events")
    op.drop_table("transcript_events")
    op.drop_column("memories", "version")
    op.drop_column("memories", "core")
    op.drop_column("memories", "evidence")
    op.drop_column("memories", "verified_at")
    op.drop_column("memories", "access_count")
