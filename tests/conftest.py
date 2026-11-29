"""Pytest fixtures and joblib mock setup for cross-environment test isolation."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[1] / ".env")


def _make_mock_mlp():
    mock = MagicMock()
    mock.predict.return_value = np.array([[
        100.0, 50.0, 8.0, 40.0, 10.0, 2.0, 5.0, 1.5, 0.75, 50.0,
    ]])
    return mock


def _make_mock_scaler():
    mock = MagicMock()
    mock.transform.side_effect = lambda x: x
    mock.inverse_transform.side_effect = lambda x: x
    return mock


def _load_real_metadata() -> dict:
    metadata_path = Path(__file__).parents[1] / "app" / "artifacts" / "model_metadata.json"
    with open(metadata_path, "r") as f:
        return json.load(f)


_mock_mlp = _make_mock_mlp()
_mock_scaler_x = _make_mock_scaler()
_mock_scaler_y = _make_mock_scaler()
_real_metadata = _load_real_metadata()


def _joblib_load_side_effect(path):
    path_str = str(path)
    if "mlp_dapoer_cia" in path_str:
        return _mock_mlp
    if "scaler_x" in path_str:
        return _mock_scaler_x
    if "scaler_y" in path_str:
        return _mock_scaler_y
    raise FileNotFoundError(f"Unexpected joblib artifact path: {path}")


# Patch joblib.load before FastAPI app import to avoid numpy pickle mismatches across Python versions
_joblib_patcher = patch("joblib.load", side_effect=_joblib_load_side_effect)
_joblib_patcher.start()


@pytest.fixture(scope="session", autouse=True)
def cleanup_joblib_patcher():
    yield
    _joblib_patcher.stop()
