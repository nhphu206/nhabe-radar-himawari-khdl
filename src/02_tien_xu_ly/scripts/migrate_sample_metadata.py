#!/usr/bin/env python3
"""Di trú liên kết cấu hình trong JSON cũ; không thay đổi bất kỳ mảng NPZ nào."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.io_utils import atomic_write_json


LEGACY_CONFIG = "configs/pipeline_v1.yaml"
CURRENT_CONFIG = "configs/pipeline.yaml"
LEGACY_CONFIG_GIT_REFERENCE = "192c264:configs/pipeline_v1.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CURRENT_CONFIG)
    parser.add_argument("--apply", action="store_true", help="Ghi thay đổi; mặc định chỉ đếm")
    args = parser.parse_args()
    config = load_config(args.config)
    root = project_path(config["paths"]["preprocessed_root"])
    candidates = 0
    already_current = 0
    for path in sorted(root.glob("*/samples/*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("pipeline_config") == CURRENT_CONFIG:
            already_current += 1
            continue
        if metadata.get("pipeline_config") != LEGACY_CONFIG:
            raise ValueError(f"Nguồn cấu hình không nhận diện được trong {path}")
        candidates += 1
        if args.apply:
            metadata["metadata_migration"] = {
                "reason": "project_layout_cleanup",
                "original_pipeline_config": LEGACY_CONFIG,
                "original_pipeline_config_git_reference": LEGACY_CONFIG_GIT_REFERENCE,
                "numeric_arrays_modified": False,
            }
            metadata["pipeline_config"] = CURRENT_CONFIG
            atomic_write_json(path, metadata)
    print({
        "candidate_files": candidates,
        "already_current": already_current,
        "applied": bool(args.apply),
    })


if __name__ == "__main__":
    main()
