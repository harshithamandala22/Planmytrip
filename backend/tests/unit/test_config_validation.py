"""Phase 13: configuration bounds and production guards."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_rejects_non_positive_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROVIDER_REQUEST_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_rejects_tsp_threshold_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TSP_BITMASK_MAX_N", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("TSP_BITMASK_MAX_N", "99")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_rejects_bad_daypart_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAYPART_MORNING", "morning")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_production_forbids_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_MODE", "true")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_production_allows_live_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_MODE", "false")
    settings = Settings(_env_file=None)
    assert settings.is_production
    assert settings.demo_mode is False
