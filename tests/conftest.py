"""Shared pytest fixtures for the Codebase Dataset Builder test-suite."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SAMPLE_PROJECT = REPO_ROOT / "examples" / "sample_project"
SAMPLE_OUTPUT = REPO_ROOT / "sample" / "sft_train_data.jsonl"

_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_BASE_URL",
    "FALLBACK_OPENAI_API_KEY",
    "FALLBACK_OPENAI_MODEL",
    "FALLBACK_OPENAI_BASE_URL",
)


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    """Keep tests offline and independent from any developer .env file."""
    from scripts import build_dataset

    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(build_dataset, "load_env", lambda workspace_root: False)
