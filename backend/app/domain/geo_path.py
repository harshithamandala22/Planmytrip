"""Path / polyline helpers for map rendering (Phase 11).

Synthetic paths are clearly labeled as demo geometry — not live road routing.
"""

from __future__ import annotations

import math
from enum import StrEnum

from app.domain.geo import Coordinates


class GeometrySource(StrEnum):
    NONE = "NONE"
    DEMO_SYNTHETIC = "DEMO_SYNTHETIC"
    PROVIDER = "PROVIDER"


def interpolate_path(
    origin: Coordinates,
    destination: Coordinates,
    *,
    points: int = 12,
    curve_offset_km: float = 0.35,
) -> tuple[tuple[float, float], ...]:
    """Deterministic slightly-curved path between two points (demo geometry)."""
    if points < 2:
        points = 2
    lat1, lon1 = origin.latitude, origin.longitude
    lat2, lon2 = destination.latitude, destination.longitude
    # Perpendicular offset for a gentle arc (not a road trace).
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    length = math.hypot(dlat, dlon) or 1e-9
    # ~1 degree lat ≈ 111 km
    offset = curve_offset_km / 111.0
    nx, ny = -dlon / length, dlat / length

    path: list[tuple[float, float]] = []
    for i in range(points):
        t = i / (points - 1)
        # Parabolic bulge peaks at midpoint
        bulge = 4 * t * (1 - t) * offset
        lat = lat1 + dlat * t + nx * bulge
        lon = lon1 + dlon * t + ny * bulge
        path.append((round(lat, 6), round(lon, 6)))
    return tuple(path)


def decode_google_polyline(encoded: str) -> tuple[tuple[float, float], ...]:
    """Decode Google encoded polyline into (lat, lon) tuples.

    Invalid / truncated encodings return an empty path rather than raising.
    """
    if not encoded:
        return ()
    coordinates: list[tuple[float, float]] = []
    index = 0
    lat = 0
    lon = 0
    length = len(encoded)
    try:
        while index < length:
            result = 0
            shift = 0
            while True:
                if index >= length:
                    raise ValueError("truncated polyline")
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            dlat = ~(result >> 1) if result & 1 else (result >> 1)
            lat += dlat

            result = 0
            shift = 0
            while True:
                if index >= length:
                    raise ValueError("truncated polyline")
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            dlon = ~(result >> 1) if result & 1 else (result >> 1)
            lon += dlon
            coordinates.append((lat / 1e5, lon / 1e5))
    except (ValueError, IndexError):
        return ()
    return tuple((round(a, 6), round(b, 6)) for a, b in coordinates)
