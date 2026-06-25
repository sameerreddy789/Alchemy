"""Shared Pytest fixtures for testing AutonomousLab."""

from __future__ import annotations

import os
import shutil
import tempfile
import pytest
from typing import Generator

from autonomouslab.state.registry import ExperimentRegistry
from autonomouslab.policies.policy_manager import PolicyManager

@pytest.fixture
def temp_dir() -> Generator[str, None, None]:
    """Provide a temporary directory and clean it up afterwards."""
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)

@pytest.fixture
def test_db_url(temp_dir: str) -> str:
    """Fixture providing a SQLite URL in a temporary directory."""
    db_path = os.path.join(temp_dir, "test_registry.db")
    return f"sqlite:///{db_path}"

@pytest.fixture
def registry(test_db_url: str) -> ExperimentRegistry:
    """Fixture providing a clean ExperimentRegistry for testing."""
    return ExperimentRegistry(test_db_url)

@pytest.fixture
def policy_manager() -> PolicyManager:
    """Fixture providing a PolicyManager loaded with default YAML configs."""
    # Use the live policies directory for standard policy tests
    policies_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "policies"
    )
    return PolicyManager(policies_dir)
