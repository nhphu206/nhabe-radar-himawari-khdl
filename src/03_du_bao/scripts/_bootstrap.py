"""Cho phép chạy script trực tiếp mà không cần cài package."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT
if ROOT.parent.name == "src" and (ROOT.parents[1] / "configs/pipeline.yaml").is_file():
    DATA_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
