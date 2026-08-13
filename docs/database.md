# Database Design

## Engine

PostgreSQL 16 (production / Docker). Tests use in-memory SQLite via portable column types in `app/db/types.py`.

Migrations: Alembic (`backend/alembic/`).

## Phase 2 schema

Migration: `20260808_0001_phase2_locations_places`

### `locations`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | Deterministic uuid5 from provider + provider_place_id |
| name | VARCHAR(255) | Indexed |
| latitude / longitude | FLOAT | Composite index |
| address | VARCHAR(500) | Nullable |
| provider | VARCHAR(50) | `demo` / `google` |
| provider_place_id | VARCHAR(255) | Nullable; unique with provider when present |
| source | ENUM | SEARCH, MANUAL, MAP_SELECTION, GOOGLE_MAPS_URL, COORDINATES |
| created_at / updated_at | TIMESTAMPTZ | Server defaults |

### `places`

| Column | Type | Notes |
|---|---|---|
| id | UUID PK | Deterministic uuid5 |
| provider | VARCHAR(50) | |
| provider_place_id | VARCHAR(255) | Unique with provider |
| name | VARCHAR(255) | Indexed |
| latitude / longitude | FLOAT | Composite index |
| address | VARCHAR(500) | Nullable |
| categories | JSONB | GIN index (PostgreSQL) |
| rating | FLOAT | 0–5 |
| popularity | FLOAT | 0–1 |
| price_level | INT | 0–4 |
| estimated_visit_duration_minutes | INT | |
| indoor_outdoor | ENUM | INDOOR / OUTDOOR / MIXED |
| accessibility | JSONB | |
| opening_hours | JSONB | Serialized `OpeningHours` |
| metadata | JSONB | Column name `metadata` (ORM attr `extra_metadata`) |
| created_at / updated_at | TIMESTAMPTZ | |

## PlacePriority

`MUST_VISIT` / `NICE_TO_HAVE` / `DISCOVERED` is a **domain enum**, not a places-table column in Phase 2. Priority is attached via `PlaceSelection` when a user classifies a place. Persisting priority against a trip waits for the Trip / TripPlacePreference schema (later phase).

## Apply migrations

```bash
cd backend
alembic upgrade head
```

Docker Compose runs `alembic upgrade head` automatically before starting uvicorn.
