"""RouteProvider interface + Demo / Google implementations."""

from app.domain.route import RouteLeg, RouteMatrix
from app.providers.routes.base import RouteProvider
from app.providers.routes.demo import DemoRouteProvider
from app.providers.routes.factory import (
    create_route_provider,
    get_route_provider,
    reset_route_provider_cache,
)
from app.providers.routes.google import GoogleRouteProvider

__all__ = [
    "DemoRouteProvider",
    "GoogleRouteProvider",
    "RouteLeg",
    "RouteMatrix",
    "RouteProvider",
    "create_route_provider",
    "get_route_provider",
    "reset_route_provider_cache",
]
