"""Compatibility wrapper for :mod:`src.dataset.homography`."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.homography import *  # noqa: F401,F403
