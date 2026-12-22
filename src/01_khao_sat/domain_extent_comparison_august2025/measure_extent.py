"""Đo phần dữ liệu mở rộng và so sánh 3 miền CAPPI, dùng cấu hình gốc chỉ đọc."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from nhabe_preprocessing.config import load_config, project_path

CAPPI_MASK = "radar_data_valid_mask"
SIDE_LENGTHS = (256, 400, 600)
TARGETS = (
    ("20250801", "0000"), ("20250807", "0400"), ("20250813", "0800"),
    ("20250819", "1200"), ("20250825", "1600"), ("20250831", "2000"),
)


def read_index(config):
    with (project_path(config["paths"]["dataset_root"]) / "index.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def axis_centers(side_km, pixels):
    spacing = side_km / pixels
    return np.linspace((-side_km + spacing) / 2, (side_km - spacing) / 2, pixels)


def outside(side, pixels, boundary):
    x = axis_centers(side, pixels)
    return (np.abs(x)[None, :] > boundary / 2) | (np.abs(x)[:, None] > boundary / 2)


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_full_month(index, destination):
    outside_256 = outside(400, 256, 256)
    series = []
    for i, row in enumerate(index, 1):
        with np.load(project_path(row["npz_path"]), allow_pickle=False) as arrays:
            valid = arrays[CAPPI_MASK]
        assert valid.shape == (256, 256) and valid.dtype == np.dtype(bool)
        valid_count = np.count_nonzero(valid)
        assert valid_count == float(row["radar_valid_fraction"]) * valid.size
        extended_count = np.count_nonzero(valid & outside_256)
        series.append({
            "sample_id": row["sample_id"],
            "signature": row["radar_signature"],
            "valid_cells_in_400": int(valid_count),
            "valid_cells_outside_256": int(extended_count),
            "percent_of_valid_outside_256": 100 * extended_count / valid_count if valid_count else None,
        })
        if i % 2000 == 0:
            print(f"Đã đọc {i} mặt nạ CAPPI", flush=True)

    groups = {}
    for signature in "AB":
        rows = [row for row in series if row["signature"] == signature]
        ratios = [row["percent_of_valid_outside_256"] for row in rows
                  if row["percent_of_valid_outside_256"] is not None]
        assert len(rows) == 4387
        groups[signature] = {
            "samples": len(rows),
            "samples_with_valid_outside_256": sum(row["valid_cells_outside_256"] > 0 for row in rows),
            "median_valid_cells_outside_256": median(row["valid_cells_outside_256"] for row in rows),
            "median_percent_of_valid_outside_256": median(ratios),
            "pooled_percent_of_valid_outside_256": 100 * sum(row["valid_cells_outside_256"] for row in rows)
            / sum(row["valid_cells_in_400"] for row in rows),
        }
    assert groups["A"]["median_valid_cells_outside_256"] == 2192
    assert groups["B"]["samples_with_valid_outside_256"] == 0
    save_csv(destination / "full_month_existing_400.csv", series)
    return {"source": "Existing 400-km CAPPI masks, all matched samples", "groups": groups}


def cycle_minutes(cycle):
    return int(cycle[:2]) * 60 + int(cycle[2:])


def choose_pairs(index):
    selected = []
    for date, target in TARGETS:
        day_rows = [row for row in index if row["date"] == date]
        cycle = min({row["himawari_cycle"] for row in day_rows},
                    key=lambda x: (abs(cycle_minutes(x) - cycle_minutes(target)), x))
        pair = sorted((row for row in day_rows if row["himawari_cycle"] == cycle),
                      key=lambda row: row["radar_signature"])
        assert [row["radar_signature"] for row in pair] == ["A", "B"]
        selected.extend({**row, "target_cycle": target} for row in pair)
    return selected


def variant(config, side, pixels):
    modified = deepcopy(config)
    extent = side * 500.0
    modified["grid"]["area_extent_m"] = [-extent, -extent, extent, extent]
    modified["grid"]["shape_yx"] = [pixels, pixels]
    modified["grid"]["pixel_size_m"] = side * 1000.0 / pixels
    modified["radar_processing"]["grid_shape"] = [1, pixels, pixels]
    return modified


def compare_grids(index, config, destination):
    from nhabe_preprocessing.common_grid import build_common_grid
    from nhabe_preprocessing.radar import classify_signature, extract_cappi, read_radar, scan_metadata

    grids = {(side, pixels): (cfg, build_common_grid(cfg))
             for side, pixels in [(256, 256), (400, 256), (600, 256), (600, 384)]
             for cfg in [variant(config, side, pixels)]}
    rows = []
    for row in choose_pairs(index):
        path = project_path(config["paths"]["radar_root"]) / row["date"][-2:] / row["radar_filename"]
        radar = read_radar(path)
        meta = scan_metadata(radar)
        assert classify_signature(meta, config) == row["radar_signature"]
        with np.load(project_path(row["npz_path"]), allow_pickle=False) as npz:
            baseline = npz[CAPPI_MASK]
            baseline_dbz = npz["radar_reflectivity_dbz"]

        for (side, pixels), (cfg, grid) in grids.items():
            dbz, valid, _ = extract_cappi(radar, meta, grid, cfg)
            beyond_400 = outside(side, pixels, 400)
            inside_256 = ~outside(side, pixels, 256)
            area = (side / pixels) ** 2
            all_cells = np.count_nonzero(valid)
            outside_cells = np.count_nonzero(valid & beyond_400)
            data = {
                "date": row["date"], "target_cycle": row["target_cycle"],
                "cycle": row["himawari_cycle"], "signature": row["radar_signature"],
                "radar_filename": row["radar_filename"], "side_km": side, "pixels": pixels,
                "pixel_step_km": side / pixels,
                "valid_cells": int(all_cells),
                "valid_area_km2": all_cells * area,
                "estimated_valid_area_in_common_256_km2": np.count_nonzero(valid & inside_256) * area,
                "valid_fraction_in_common_256_percent": float(100 * np.mean(valid[inside_256])),
                "valid_cells_outside_400": int(outside_cells),
                "valid_area_outside_400_km2": outside_cells * area,
                "percent_of_valid_outside_400": 100 * outside_cells / all_cells if all_cells else None,
            }
            if side == 400:
                data["mask_cells_different_from_stored_400"] = int(np.count_nonzero(valid != baseline))
                data["dbz_cells_different_from_stored_400"] = int(np.count_nonzero(
                    valid & baseline & (dbz != baseline_dbz)
                ))
            elif pixels == 384:
                crop = np.s_[64:320, 64:320]
                data["mask_cells_different_from_stored_400"] = int(np.count_nonzero(valid[crop] != baseline))
                data["dbz_cells_different_from_stored_400"] = int(np.count_nonzero(
                    valid[crop] & baseline & (dbz[crop] != baseline_dbz)
                ))
            else:
                data["mask_cells_different_from_stored_400"] = None
                data["dbz_cells_different_from_stored_400"] = None
            rows.append(data)
        print(f"Đã so sánh 4 lưới cho {row['radar_filename']}", flush=True)

    save_csv(destination / "representative_comparison.csv", rows)
    results = []
    for (side, pixels) in grids:
        for signature in "AB":
            group = [r for r in rows if (r["side_km"], r["pixels"], r["signature"]) == (side, pixels, signature)]
            columns = ("valid_area_km2", "valid_fraction_in_common_256_percent", "valid_area_outside_400_km2", "percent_of_valid_outside_400")
            results.append({
                "side_km": side, "pixels": pixels, "pixel_step_km": side / pixels,
                "signature": signature, "volumes": len(group),
                **{f"median_{key}": median(r[key] for r in group) for key in columns},
                "volumes_with_valid_cells_outside_400": sum(r["valid_cells_outside_400"] > 0 for r in group),
                "overlap_mask_mismatch_counts": [r["mask_cells_different_from_stored_400"] for r in group]
                if side == 400 or pixels == 384 else None,
                "overlap_dbz_mismatch_counts": [r["dbz_cells_different_from_stored_400"] for r in group]
                if side == 400 or pixels == 384 else None,
            })
    return {
        "scope": "Six A/B pairs across August 2025 selected by day and nominal cycle, four temporary grids per volume",
        "selected_pairs": {r["date"]: r["cycle"] for r in rows},
        "summary": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("month", "sample"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    config = load_config()
    index = read_index(config)
    assert len(index) == 8774
    function = summarize_full_month if args.mode == "month" else compare_grids
    result = (function(index, args.destination) if args.mode == "month"
              else function(index, config, args.destination))
    (args.destination / f"{args.mode}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
