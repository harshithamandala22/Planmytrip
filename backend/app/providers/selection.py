"""Shared helper for DEMO_MODE + per-provider override resolution."""

from __future__ import annotations


def resolve_provider_mode(
    configured: str | None,
    *,
    demo_mode: bool,
    live_default: str,
) -> str:
    """Resolve ``auto|demo|<live>`` against DEMO_MODE.

    - ``auto`` / empty → demo when DEMO_MODE else ``live_default``
    - explicit ``demo`` → always demo
    - any other value → that provider name (normalized lower-case)
    """
    key = (configured or "auto").strip().lower()
    if key in {"", "auto"}:
        return "demo" if demo_mode else live_default
    return key
