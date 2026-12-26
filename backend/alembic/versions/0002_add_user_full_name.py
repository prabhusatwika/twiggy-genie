"""add user full_name

Revision ID: 0002_add_user_full_name
Revises: 0001_initial_schema
Create Date: 2026-12-27 01:25:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0002_add_user_full_name"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable full_name column to users for web accounts without breaking existing rows."""
    op.add_column("users", sa.Column("full_name", sa.String(length=120), nullable=True))


def downgrade() -> None:
    """Remove full_name column from users."""
    op.drop_column("users", "full_name")
