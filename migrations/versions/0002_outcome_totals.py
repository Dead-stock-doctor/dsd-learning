"""A batch's sales over its whole life on each outcome (D68)."""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("outcome", sa.Column("total_revenue", sa.Float(), nullable=True), schema="learning")
    op.add_column("outcome", sa.Column("total_units_sold", sa.Integer(), nullable=True), schema="learning")


def downgrade() -> None:
    op.drop_column("outcome", "total_units_sold", schema="learning")
    op.drop_column("outcome", "total_revenue", schema="learning")
