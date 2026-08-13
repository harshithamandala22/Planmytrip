from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.base import Base
from app.db.session import get_db_session
from app.main import app
from app.providers.llm.factory import reset_llm_provider_cache
from app.providers.places.factory import reset_place_provider_cache
from app.providers.routes.factory import reset_route_provider_cache
from app.providers.weather.factory import reset_weather_provider_cache


@pytest.fixture(autouse=True)
def _isolate_providers_from_developer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite on Demo adapters unless a test overrides env vars.

    Developers may set DEMO_MODE=false + live keys in backend/.env; tests must
    remain deterministic and must not call Google / OpenWeather / Gemini.
    """
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("PLACE_PROVIDER", "auto")
    monkeypatch.setenv("ROUTE_PROVIDER", "auto")
    monkeypatch.setenv("WEATHER_PROVIDER", "auto")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    get_settings.cache_clear()
    reset_place_provider_cache()
    reset_route_provider_cache()
    reset_weather_provider_cache()
    reset_llm_provider_cache()
    yield
    get_settings.cache_clear()
    reset_place_provider_cache()
    reset_route_provider_cache()
    reset_weather_provider_cache()
    reset_llm_provider_cache()


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    async def _override_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
