"""learning.offer_seen: agent offers already turned into lessons (D72)."""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "offer_seen", sa.Column("deal_id", sa.Text, primary_key=True), sa.Column("sim_day", sa.Integer, nullable=False),
        sa.Column("seen_at", sa.DateTime(timezone=True), server_default=sa.func.now()), schema="learning")


def downgrade() -> None:
    op.drop_table("offer_seen", schema="learning")
