from __future__ import annotations

from app.config import Settings, get_settings


def test_default_demo_mode_is_true() -> None:
    settings = Settings(_env_file=None)
    assert settings.demo_mode is True


def test_tsp_bitmask_threshold_is_configurable(monkeypatch) -> None:
    monkeypatch.setenv("TSP_BITMASK_MAX_N", "20")
    settings = Settings(_env_file=None)
    assert settings.tsp_bitmask_max_n == 20


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
