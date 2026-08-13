"""Portable column type helpers.

Production runs exclusively on PostgreSQL, but the test suite runs against
SQLite (see `tests/conftest.py`) so it stays fast and dependency-free. These
helpers pick the PostgreSQL-native type in production while falling back to
a SQLite-compatible equivalent for tests.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import JSON, String, TypeDecorator
from sqlalchemy.dialects import postgresql
from sqlalchemy.types import TypeEngine


class GUID(TypeDecorator):
    """UUID column: native UUID on PostgreSQL, CHAR(36) elsewhere.

    Ensures Python `uuid.UUID` values bind correctly on SQLite (which has no
    native UUID type) while still using PostgreSQL's UUID type in production.
    """

    impl = String(36)
    cache_ok = True

    def load_dialect_impl(self, dialect):  # type: ignore[no-untyped-def]
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.UUID(as_uuid=True))
        return dialect.type_descriptor(String(36))

    def process_bind_param(self, value: Any, dialect) -> Any:  # type: ignore[no-untyped-def]
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
        return str(value)

    def process_result_value(self, value: Any, dialect) -> uuid.UUID | None:  # type: ignore[no-untyped-def]
        if value is None:
            return None
        if isinstance(value, uuid.UUID):
            return value
        return uuid.UUID(str(value))


def PortableJSON() -> TypeEngine:
    """JSON-ish column: `JSONB` (indexable) on PostgreSQL, `JSON` elsewhere."""
    return postgresql.JSONB().with_variant(JSON(), "sqlite")


class StringList(TypeDecorator):
    """A list[str] column: PostgreSQL JSONB, portable JSON elsewhere.

    Kept as JSON rather than PostgreSQL's native ARRAY type so the exact
    same model definitions work against SQLite in tests without a second
    code path -- `categories` is filtered in Python, not via SQL array
    operators, so this costs nothing functionally at this stage.
    """

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):  # type: ignore[no-untyped-def]
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.JSONB())
        return dialect.type_descriptor(JSON())
