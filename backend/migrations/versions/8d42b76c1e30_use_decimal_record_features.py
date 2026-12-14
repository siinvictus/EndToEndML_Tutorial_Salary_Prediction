"""Store employee record features as decimals.

Revision ID: 8d42b76c1e30
Revises: ca332a04e22a
Create Date: 2026-12-13

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "8d42b76c1e30"
down_revision: Union[str, Sequence[str], None] = "ca332a04e22a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("employee_records") as batch_op:
        batch_op.alter_column(
            "exam_score",
            existing_type=sa.Integer(),
            type_=sa.Float(),
            existing_nullable=False,
        )
        batch_op.alter_column(
            "years_exp",
            existing_type=sa.Integer(),
            type_=sa.Float(),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("employee_records") as batch_op:
        batch_op.alter_column(
            "exam_score",
            existing_type=sa.Float(),
            type_=sa.Integer(),
            existing_nullable=False,
            postgresql_using="ROUND(exam_score)::integer",
        )
        batch_op.alter_column(
            "years_exp",
            existing_type=sa.Float(),
            type_=sa.Integer(),
            existing_nullable=False,
            postgresql_using="ROUND(years_exp)::integer",
        )
