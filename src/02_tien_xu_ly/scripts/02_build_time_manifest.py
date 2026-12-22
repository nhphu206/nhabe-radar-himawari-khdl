#!/usr/bin/env python3
"""Ghép trung điểm volume radar với thời gian dòng Himawari tại Nhà Bè."""

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.himawari import iso_utc
from nhabe_preprocessing.inventory import (
    TIME_MANIFEST_FIELDS, adopt_verified_legacy_manifest, build_time_manifest,
    collect_himawari_timings,
)
from nhabe_preprocessing.io_utils import atomic_write_csv, read_csv
from nhabe_preprocessing.time_matching import parse_utc


def radar_inventory_from_manifest(path: Path) -> list[dict[str, str]]:
    """Tính lại trung điểm bằng giờ bắt đầu/kết thúc radar đã lưu."""
    rows = []
    for row in read_csv(path):
        start = parse_utc(row["radar_time_start_utc"])
        end = parse_utc(row["radar_time_end_utc"])
        midpoint = start + (end - start) / 2
        if end < start or midpoint != parse_utc(row["radar_representative_time_utc"]):
            raise ValueError(f"Mốc radar không nhất quán: {row['radar_filename']}")
        rows.append({
            "date": row["date"],
            "radar_filename": row["radar_filename"],
            "signature": row["radar_signature"],
            "observation_start_utc": row["radar_time_start_utc"],
            "observation_end_utc": row["radar_time_end_utc"],
            "representative_time_utc": iso_utc(midpoint),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipeline.yaml")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--adopt-verified-manifest", type=Path,
        help="Di trú nguyên bảng đã có, bỏ qua bước tính giờ và ghép lại",
    )
    source.add_argument(
        "--radar-times-from-manifest", type=Path,
        help="Dùng lại giờ ray đầu/cuối radar đã lưu và ghép lại từ giờ dòng Himawari",
    )
    parser.add_argument("--output", type=Path, help="Đường dẫn CSV đầu ra")
    args = parser.parse_args()
    config = load_config(args.config)
    inventory_root = project_path(config["paths"]["inventory_root"])
    destination = args.output or inventory_root / "time_manifest.csv"
    if args.adopt_verified_manifest:
        rows = adopt_verified_legacy_manifest(args.adopt_verified_manifest)
    else:
        if args.radar_times_from_manifest:
            if destination.resolve() == args.radar_times_from_manifest.resolve():
                parser.error("--output phải khác tệp nguồn của --radar-times-from-manifest")
            radar = radar_inventory_from_manifest(args.radar_times_from_manifest)
        else:
            radar = read_csv(inventory_root / "radar_inventory.csv")
        himawari = collect_himawari_timings(config)
        rows = build_time_manifest(radar, himawari, config)
    atomic_write_csv(destination, rows, TIME_MANIFEST_FIELDS)
    counts = Counter(row["time_match_status"] for row in rows)
    print(f"Đã ghi {len(rows)} dòng: {destination}")
    print("Trạng thái:", dict(counts))


if __name__ == "__main__":
    main()
