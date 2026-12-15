"""Shared pytest configuration.

pytest puts the *rootdir of the test file* on sys.path, which is tests/, not the repo
root, so `from model import ...` fails on a plain `pytest tests/`. Putting the repo root
on the path here means the suite runs the same way however it is invoked.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "network: test needs network access, typically to download a checkpoint from "
        "the Hugging Face Hub. Deselect with -m 'not network'.",
    )
