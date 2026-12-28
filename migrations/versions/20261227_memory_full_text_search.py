"""full-text search column on memories

Revision ID: 5a9c1e7b3f20
Revises: 2f8e6a1c9d47
Create Date: 2026-12-27 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "5a9c1e7b3f20"
down_revision = "2f8e6a1c9d47"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column(
            "search",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=True,
        ),
    )
    op.create_index("idx_memories_search", "memories", ["search"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("idx_memories_search", table_name="memories")
    op.drop_column("memories", "search")
