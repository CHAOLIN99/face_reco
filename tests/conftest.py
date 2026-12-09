import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def app_module(tmp_path, monkeypatch):
    """Import app.py with its data directory pointed at an empty temp folder."""
    monkeypatch.setenv("FACE_REC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FACE_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("FACE_EVAL_API", raising=False)
    sys.modules.pop("app", None)
    module = importlib.import_module("app")
    module.app.config["TESTING"] = True
    yield module
    sys.modules.pop("app", None)


@pytest.fixture
def client(app_module):
    return app_module.app.test_client()
