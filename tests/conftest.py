"""Shared test setup: every test keeps the manager settings in its own tmp_path."""

import pytest

from credit_copilot import settings


@pytest.fixture(autouse=True)
def settings_in_tmp_path(monkeypatch, tmp_path):
    """settings.json and settings_log.csv live in tmp_path, never the real ones; no PIN set."""
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "SETTINGS_LOG", tmp_path / "settings_log.csv")
    monkeypatch.delenv("MANAGER_PIN", raising=False)
