"""learning.outcome, batch_regret, nightly_run, daily_regret

Revision ID: 0001
"""
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None
S = "learning"


def _key():
    return [sa.Column("learning_on", sa.Boolean, primary_key=True),
            sa.Column("sim_day", sa.Integer, primary_key=True)]


def upgrade() -> None:
    op.execute(f"CREATE SCHEMA IF NOT EXISTS {S}")
    op.create_table(
        "outcome", *_key(), sa.Column("batch_id", sa.Text, primary_key=True),
        sa.Column("category", sa.Text, nullable=False),
        sa.Column("hours_to_expiry", sa.Float, nullable=False), sa.Column("bucket", sa.Text, nullable=False),
        sa.Column("revenue", sa.Float, nullable=False), sa.Column("units_sold", sa.Integer, nullable=False),
        sa.Column("units_wasted", sa.Integer, nullable=False), sa.Column("actions", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema=S)
    op.create_table(
        "batch_regret", *_key(), sa.Column("batch_id", sa.Text, primary_key=True),
        sa.Column("category", sa.Text, nullable=False), sa.Column("bucket", sa.Text, nullable=False),
        sa.Column("actual", sa.Float, nullable=False), sa.Column("best", sa.Float, nullable=False),
        sa.Column("best_arm", sa.Float, nullable=False), sa.Column("regret", sa.Float, nullable=False),
        sa.Column("recovery_by_arm", sa.JSON, nullable=False), schema=S)
    op.create_index("batch_regret_cat_bucket_idx", "batch_regret",
                    ["learning_on", "category", "bucket", "sim_day"], schema=S)
    op.create_table(
        "nightly_run", *_key(), sa.Column("status", sa.Text, nullable=False),
        sa.Column("summary", sa.JSON), sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema=S)
    op.create_table(
        "daily_regret", sa.Column("sim_day", sa.Integer, primary_key=True),
        sa.Column("learning_on", sa.Boolean, primary_key=True),
        sa.Column("total_regret", sa.Float, nullable=False), schema=S)


def downgrade() -> None:
    for t in ("daily_regret", "nightly_run", "batch_regret", "outcome"):
        op.drop_table(t, schema=S)
