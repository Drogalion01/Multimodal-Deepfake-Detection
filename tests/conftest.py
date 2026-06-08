"""Shared fixtures for the test suite."""

import sys
from pathlib import Path

import pytest

# Make the Scripts directory importable so tests can ``import model_utils`` etc.
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "Scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
