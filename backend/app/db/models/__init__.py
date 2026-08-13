"""ORM model package.

Models are introduced incrementally, phase by phase (Location and Place in
Phase 2, Trip/Constraint in Phase 6, Itinerary/Route in Phase 7, etc.) to
keep each migration focused and reviewable. Import new model modules here so
Alembic's autogeneration can discover them via `app.db.base.Base.metadata`.
"""

from app.db.models.location import LocationModel
from app.db.models.place import PlaceModel

__all__ = ["LocationModel", "PlaceModel"]
