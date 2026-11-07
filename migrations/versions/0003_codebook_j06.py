"""Codebook j0.6: an E10 subtype and a local-notation flag on labels; room for "belirlenemedi".

Existing labels are kept as they are (H codes up to j0.5); the new columns stay empty for them. The error
type column grows from 8 to 16 characters for "belirlenemedi". SQLite does not enforce VARCHAR lengths, so
the column is only altered on other databases, which keeps the SQLite table from being rebuilt.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-07
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if "annotations" not in sa.inspect(bind).get_table_names():   # pilot databases had no labels yet
        return
    with op.batch_alter_table("annotations") as batch:
        batch.add_column(sa.Column("error_subtype", sa.String(8), nullable=True))
        batch.add_column(sa.Column("local_notation", sa.Boolean(), nullable=True))
    if bind.dialect.name != "sqlite":
        op.alter_column("annotations", "error_type", type_=sa.String(16), existing_type=sa.String(8))


def downgrade() -> None:
    bind = op.get_bind()
    if "annotations" not in sa.inspect(bind).get_table_names():
        return
    if bind.dialect.name != "sqlite":
        op.alter_column("annotations", "error_type", type_=sa.String(8), existing_type=sa.String(16))
    with op.batch_alter_table("annotations") as batch:
        batch.drop_column("local_notation")
        batch.drop_column("error_subtype")
