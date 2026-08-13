"""Provider layer: interfaces + adapters for all external integrations.

Defines provider contracts and concrete adapters. Provider selection is
configuration-driven via factories (e.g. `get_place_provider()`). The core
domain and optimization layers never import a concrete adapter.
"""

from app.providers.llm import (
    LLMProvider,
    create_llm_provider,
    get_llm_provider,
)
from app.providers.places import (
    PlaceProvider,
    create_place_provider,
    get_place_provider,
)
from app.providers.routes import (
    RouteProvider,
    create_route_provider,
    get_route_provider,
)
from app.providers.weather import (
    WeatherProvider,
    create_weather_provider,
    get_weather_provider,
)

__all__ = [
    "PlaceProvider",
    "RouteProvider",
    "WeatherProvider",
    "LLMProvider",
    "create_place_provider",
    "create_route_provider",
    "create_weather_provider",
    "create_llm_provider",
    "get_place_provider",
    "get_route_provider",
    "get_weather_provider",
    "get_llm_provider",
]
