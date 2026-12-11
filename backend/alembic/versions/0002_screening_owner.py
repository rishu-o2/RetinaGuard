"""record which user created each screening

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = '0002'
down_revision: Union[str, None] = '0001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # batch mode so the FK can be added on SQLite as well as PostgreSQL
    with op.batch_alter_table('screenings') as batch_op:
        batch_op.add_column(sa.Column('created_by_id', sa.String(length=36), nullable=True))
        batch_op.create_index(op.f('ix_screenings_created_by_id'), ['created_by_id'], unique=False)
        batch_op.create_foreign_key(
            'fk_screenings_created_by_id_users', 'users', ['created_by_id'], ['id']
        )


def downgrade() -> None:
    with op.batch_alter_table('screenings') as batch_op:
        batch_op.drop_constraint('fk_screenings_created_by_id_users', type_='foreignkey')
        batch_op.drop_index(op.f('ix_screenings_created_by_id'))
        batch_op.drop_column('created_by_id')
