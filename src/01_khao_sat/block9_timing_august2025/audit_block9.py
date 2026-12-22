"""Kiểm tra các mốc Block 9 kẹp tọa độ dòng Nhà Bè trong tháng 08/2025."""

from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
import struct
import sys

from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.himawari import (
    MJD_EPOCH, first_bzip_stream, hsd_filename, iso_utc, parse_hsd_header,
)
from nhabe_preprocessing.io_utils import atomic_write_csv, read_csv
from nhabe_preprocessing.time_matching import match_all, parse_utc


def observation_pairs(data: bytes) -> list[tuple[int, float]]:
    """Block 9: số lượng rồi tới các cặp số dòng nguyên và thời gian MJD."""
    offset = 0
    assert data[5] == 0, "Chỉ đọc HSD little-endian như pipeline hiện tại"
    for block in range(1, 10):
        number, length = struct.unpack_from("<BH", data, offset)
        assert number == block and offset + length <= len(data)
        if block == 9:
            count = struct.unpack_from("<H", data, offset + 3)[0]
            assert length >= 5 + count * 10
            pairs = list(struct.iter_unpack("<Hd", data[offset + 5:offset + 5 + count * 10]))
            assert len(pairs) >= 2
            assert all(a[0] < b[0] for a, b in zip(pairs, pairs[1:]))
            return pairs
        offset += length
    raise ValueError("Thiếu Block 9")


def utc(mjd: float) -> str:
    return iso_utc(MJD_EPOCH + timedelta(days=mjd))


def inspect(compressed: bytes, row: dict, line: float, source: str) -> dict:
    data = first_bzip_stream(compressed)
    pairs = observation_pairs(data)
    target_pixel = round(line)
    exact = next((item for item in pairs if item[0] == line), None)
    pixel = next((item for item in pairs if item[0] == target_pixel), None)
    below = max(item for item in pairs if item[0] <= line)
    above = min(item for item in pairs if item[0] >= line)
    nearest = min(pairs, key=lambda item: (abs(item[0] - line), item[0]))
    actual = parse_hsd_header(data, row["date"], row["cycle"], line)["local_nhabe_line_time_utc"]
    assert actual == row["local_nhabe_line_time_utc"], (row["date"], row["cycle"], actual, row)
    return {
        "date": row["date"],
        "cycle": row["cycle"],
        "source": source,
        "target_line_is_listed": exact is not None,
        "nearest_integer_line": target_pixel,
        "nearest_integer_line_is_listed": pixel is not None,
        "line_below": below[0],
        "line_above": above[0],
        "time_below_utc": utc(below[1]),
        "time_above_utc": utc(above[1]),
        "bracketing_times_identical": below[1] == above[1],
        "time_interpolated_utc": actual,
        "time_nearest_listed_line_utc": utc(nearest[1]),
        "time_interpolated_is_already_listed": actual in {utc(mjd) for _, mjd in pairs},
        "interpolated_minus_nearest_seconds": (parse_utc(actual) - parse_utc(utc(nearest[1]))).total_seconds(),
        "interpolated_equals_block1_end": actual == row["observation_end_utc"],
    }


def scan(staging_dir: Path, configs: dict, timing_rows: list[dict]) -> list[dict]:
    output = []
    line = float(configs["himawari"]["nha_be_full_disk_line_one_based"])
    for row in timing_rows:
        date, cycle = row["date"], row["cycle"]
        paths = configs["paths"]
        root = (project_path(paths["himawari_day01_root"]).parent if date == "20250801"
                else project_path(paths["himawari_staging_root"]))
        filename = hsd_filename(date, cycle, configs["himawari"]["timing_band"], configs["himawari"]["timing_segment"])
        local = root / date / cycle / filename
        if not local.is_file() and date == "20250801":
            local = project_path(paths["himawari_staging_root"]) / date / cycle / filename
        prefix = staging_dir / f"{date}_{cycle}.prefix"
        if local.is_file():
            with local.open("rb") as stream:
                compressed = stream.read(1_000_000)
            result = inspect(compressed, row, line, "LOCAL_HSD")
        elif prefix.is_file():
            result = inspect(prefix.read_bytes(), row, line, "PUBLIC_HSD_BYTE_RANGE")
        else:
            continue
        output.append(result)
        if len(output) % 1000 == 0:
            print(f"Đã kiểm tra {len(output)} Block 9", flush=True)
    return output


def summarize(staging_dir: Path, output: list[dict], timing_rows: list[dict], config: dict) -> None:
    by_cycle = {(row["date"], row["cycle"]): row for row in output}
    candidates = [
        {**row, "local_nhabe_line_time_utc": by_cycle[(row["date"], row["cycle"])]["time_nearest_listed_line_utc"]}
        for row in timing_rows
        if (row["date"], row["cycle"]) in by_cycle
    ]
    radar_rows = read_csv(project_path("output/inventory/time_manifest.csv"))
    baseline = {row["radar_filename"]: row["matched_himawari_cycle"] for row in radar_rows
                if row["time_match_status"] == "MATCHED"}
    alternative = match_all(radar_rows, candidates, config["time_alignment"]["maximum_absolute_delta_seconds"])
    changed_times_accepted = sum(
        row["radar_filename"] in baseline and prior["time_match_status"] == "MATCHED"
        and (row["himawari_local_line_time_utc"] != prior["himawari_local_line_time_utc"]
             or float(row["signed_delta_seconds"]) != float(prior["signed_delta_seconds"]))
        for row, prior in zip(alternative, radar_rows, strict=True)
    )
    nearest_pairs = {row["radar_filename"]: row["matched_himawari_cycle"] for row in alternative
                     if row["time_match_status"] == "MATCHED"}
    unequal = [row for row in output if not row["bracketing_times_identical"]]
    result = {
        "total_nominal_cycles": 4464,
        "cycles_with_project_line_times": len(timing_rows),
        "headers_inspected": len(output),
        "headers_by_source": dict(Counter(row["source"] for row in output)),
        "timings_without_inspected_header": sorted(
            set((row["date"], row["cycle"]) for row in timing_rows) - by_cycle.keys()
        ),
        "nominal_cycles_without_project_line_time": 4464 - len(timing_rows),
        "target_line_one_based": config["himawari"]["nha_be_full_disk_line_one_based"],
        "exact_target_line_listed": sum(row["target_line_is_listed"] for row in output),
        "nearest_integer_line_listed": sum(row["nearest_integer_line_is_listed"] for row in output),
        "brackets_counts": {f"{lo}/{hi}": n for (lo, hi), n in Counter(
            (row["line_below"], row["line_above"]) for row in output
        ).items()},
        "same_bracket_time": len(output) - len(unequal),
        "different_bracket_time": len(unequal),
        "interpolated_time_is_already_listed": sum(row["time_interpolated_is_already_listed"] for row in output),
        "interpolated_equals_block1_end": sum(row["interpolated_equals_block1_end"] for row in output),
        "max_abs_nearest_diff_seconds": max(abs(row["interpolated_minus_nearest_seconds"]) for row in output),
        "nearest_comparison_covers_all_candidates": len(candidates) == len(timing_rows),
        "nearest_accepted_pairs": len(nearest_pairs),
        "nearest_vs_interpolated_added_samples": len(nearest_pairs.keys() - baseline.keys()),
        "nearest_vs_interpolated_removed_samples": len(baseline.keys() - nearest_pairs.keys()),
        "nearest_vs_interpolated_changed_cycles": sum(
            cycle != baseline.get(filename) for filename, cycle in nearest_pairs.items() if filename in baseline
        ),
        "nearest_vs_interpolated_changed_times_accepted": changed_times_accepted,
        "example_20250802_0000": by_cycle[("20250802", "0000")],
    }
    if unequal:
        result["example_with_different_bracket_times"] = max(
            unequal, key=lambda row: abs(row["interpolated_minus_nearest_seconds"])
        )
    (staging_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


destination = Path(sys.argv[1])
configuration = load_config()
timings = read_csv(project_path("output/inventory/himawari_line_times.csv"))
rows = scan(destination, configuration, timings)
atomic_write_csv(destination / "block9_brackets.csv", rows, tuple(rows[0]))
summarize(destination, rows, timings, configuration)
