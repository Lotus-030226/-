"""Global test isolation: tests never write to the main MLflow store."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_tracking_store(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every test at a temporary tracking root and ignore any configured server."""
    root = tmp_path_factory.mktemp("tracking_root")
    monkeypatch.setenv("TRACKING_LOCAL_ROOT", str(root))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    return root
