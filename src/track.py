"""Compatibility wrapper for :mod:`src.dataset.track`."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.track import *  # noqa: F401,F403


if __name__ == "__main__":
    run(parse_args())
