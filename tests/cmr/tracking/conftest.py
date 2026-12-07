"""Provides isolation fixtures for cmr.tracking tests."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_mlflow_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevents tests from talking to a host MLFLOW_TRACKING_URI server."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
