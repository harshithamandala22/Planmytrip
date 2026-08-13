"""Declarative base for all ORM models.

Models are added under `app/db/models/` in later phases (Trip, Location,
Place, Itinerary, ...). Importing this module must remain cheap and free of
side effects so Alembic autogeneration stays fast and predictable.
"""

from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base class for ORM models."""
