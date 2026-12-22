"""Cho phép chạy script trực tiếp mà không cần cài package."""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
