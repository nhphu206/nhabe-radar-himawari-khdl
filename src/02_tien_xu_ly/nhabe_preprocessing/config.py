"""Đọc cấu hình và dựng đường dẫn độc lập với thư mục hiện hành."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


source_root = Path(__file__).resolve().parents[2]
if source_root.name == "src":
    source_root = source_root.parent

PREPROCESSING_ROOT = Path(os.environ.get("NHABE_PREPROCESSING_ROOT", source_root)).resolve()

# The academic project now contains code, data, output and report together.
# Overrides remain available for explicitly selected external data workspaces.
WORKSPACE_ROOT = Path(
    os.environ.get(
        "NHABE_WORKSPACE_ROOT",
        os.environ.get("NHABE_PROJECT_ROOT", PREPROCESSING_ROOT),
    )
).resolve()
PROJECT_ROOT = WORKSPACE_ROOT
DEFAULT_CONFIG_PATH = PREPROCESSING_ROOT / "configs" / "pipeline.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Đọc cấu hình YAML và kiểm tra các nhóm bắt buộc."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PREPROCESSING_ROOT / config_path
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    required = {
        "paths", "radar", "grid", "radar_processing", "himawari",
        "time_alignment", "sample_contract", "expected_results",
    }
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"Cấu hình thiếu nhóm bắt buộc: {missing}")
    value["_config_path"] = str(config_path)
    return value


def project_path(value: str | Path) -> Path:
    """Chuyển đường dẫn tương đối trong cấu hình thành đường dẫn tuyệt đối."""
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path
