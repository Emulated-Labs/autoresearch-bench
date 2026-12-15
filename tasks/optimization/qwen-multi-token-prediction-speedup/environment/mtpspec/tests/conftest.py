"""Shared fixtures for the toy tests.

The model directory comes from $AUTORESEARCH_MODEL_PATH. The fixtures are
session-scoped: one model load amortizes across the whole run. On CPU these
tests take a few minutes; they are correctness checks, not benchmarks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtpspec import MTPHead, TargetModel  # noqa: E402


def pytest_configure(config):
    if not os.environ.get("AUTORESEARCH_MODEL_PATH"):
        pytest.exit("AUTORESEARCH_MODEL_PATH is not set", returncode=3)


@pytest.fixture(scope="session")
def target() -> TargetModel:
    return TargetModel()


@pytest.fixture(scope="session")
def head(target: TargetModel) -> MTPHead:
    return MTPHead.from_checkpoint(target)


@pytest.fixture(scope="session")
def app_root() -> Path:
    return Path(__file__).resolve().parents[1]


PROMPTS = [
    "The history of the Roman Republic begins with the overthrow of the monarchy in 509 BC. In the centuries that followed,",
    "def quicksort(values):\n    \"\"\"Sort a list with the quicksort algorithm.\"\"\"\n",
    "Dear team,\n\nAfter reviewing the quarterly numbers, I want to highlight three things:",
]
