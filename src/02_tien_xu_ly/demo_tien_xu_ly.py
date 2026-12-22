"""Chạy bước 04 trên hai lượt radar A/B minh họa, ghi sản phẩm vào thư mục tạm."""

import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np


SOURCE_DIR = Path(__file__).resolve().parent
DATE = "20250802"
CYCLE = "0000"
SAMPLES = {"A": "NHB250802000008.RAWLUFC", "B": "NHB250802000303.RAWLUFG"}


def main():
    sys.path.insert(0, str(SOURCE_DIR))
    from nhabe_preprocessing.config import load_config, project_path
    from nhabe_preprocessing.preprocess import process_day

    config = load_config()
    source_manifest = project_path(config["paths"]["inventory_root"]) / "time_manifest.csv"
    with source_manifest.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = [
            row for row in reader
            if row["date"] == DATE
            and row["matched_himawari_cycle"] == CYCLE
            and row["time_match_status"] == "MATCHED"
            and row["radar_filename"] in SAMPLES.values()
        ]
        fields = reader.fieldnames
    signatures = {row["radar_signature"]: row["radar_filename"] for row in rows}
    if len(rows) != 2 or signatures != SAMPLES:
        raise ValueError("Bảng thời gian phải có đúng hai lượt A và B của ví dụ ngày 02/08/2025.")

    work = Path(tempfile.mkdtemp(prefix="nhabe-bao-ve-"))
    inventory = work / "inventory"
    inventory.mkdir()
    with (inventory / "time_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    output = work / "preprocessed"
    config["paths"]["inventory_root"] = str(inventory)
    config["paths"]["preprocessed_root"] = str(output)

    print(f"Chu kỳ {DATE} {CYCLE} UTC, một lượt A và một lượt B.", flush=True)
    print(f"Đầu ra mới: {output / DATE}", flush=True)
    print("Đang đọc RAW/HSD và tạo hai cặp NPZ/JSON...", flush=True)
    started = perf_counter()
    summary = process_day(DATE, config)
    print(f"{summary['status']}: {summary['valid_samples']} mẫu hợp lệ trong {perf_counter() - started:.1f} giây.")

    row, column = 122, 144
    b13 = config["himawari"]["bands"].index("B13")
    for signature, filename in SAMPLES.items():
        path = output / DATE / "samples" / (filename.replace(".", "_") + ".npz")
        with np.load(path, allow_pickle=False) as arrays:
            radar = arrays["radar_reflectivity_dbz"][row, column]
            brightness = arrays["himawari_bt"][b13, row, column]
            print(f"Mẫu {signature}, ô [{row}, {column}]: {radar:.2f} dBZ, B13 {brightness:.2f} K")


if __name__ == "__main__":
    main()
