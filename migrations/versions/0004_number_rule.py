"""How an ambiguous number ("1.250") was read: the rule used and whether the other reading changes the verdict.

Existing verdicts are kept as they are; the new columns stay empty for them until a run is re-verified.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-07
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "verifications" not in sa.inspect(op.get_bind()).get_table_names():   # pilot databases
        return
    with op.batch_alter_table("verifications") as batch:
        batch.add_column(sa.Column("number_rule", sa.String(16), nullable=True))
        batch.add_column(sa.Column("reading_sensitive", sa.Boolean(), nullable=True))


def downgrade() -> None:
    if "verifications" not in sa.inspect(op.get_bind()).get_table_names():
        return
    with op.batch_alter_table("verifications") as batch:
        batch.drop_column("reading_sensitive")
        batch.drop_column("number_rule")
