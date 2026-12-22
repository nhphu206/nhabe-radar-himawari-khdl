"""Đọc số liệu hoặc mở mã Small U-Net của Chương 6."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent
STEPS = {
    "ghep-cap": "09_build_forecast_pairs.py",
    "chuan-hoa": "10_compute_train_statistics.py",
    "giu-nguyen": "12_evaluate_persistence.py",
    "huan-luyen": "15_train_official.py",
    "kiem-thu": "16_evaluate_locked_test.py",
}
METHODS = {
    "persistence": "Giữ nguyên ảnh",
    "radar_unet": "Small U-Net radar",
    "multimodal_unet": "Small U-Net radar và Himawari",
}


def show_results():
    path = ROOT / "output/forecasting/final_evaluation/method_comparison.csv"
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = METHODS[row["method"]]
            mae = f"{float(row['mae_dbz']):.3f}".replace(".", ",")
            rmse = f"{float(row['rmse_dbz']):.3f}".replace(".", ",")
            print(f"{label}: {row['pairs']} cặp, MAE {mae} dBZ, RMSE {rmse} dBZ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true", help="In mã của bước đã chọn.")
    parser.add_argument("--checkout", type=Path, help="Checkout mã khi chạy kiểm thử chính thức.")
    parser.add_argument("step", nargs="?", default="so-lieu", choices=("so-lieu", *STEPS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Đối số cho tệp dự báo.")
    args = parser.parse_args()

    if args.step == "so-lieu":
        show_results()
        return 0

    reference_script = REFERENCE / "scripts" / STEPS[args.step]
    if args.source:
        print(reference_script.read_text(encoding="utf-8"), end="")
        return 0
    if not args.arguments:
        print(reference_script)
        return 0
    if args.step == "kiem-thu" and args.checkout is None and args.arguments != ["--help"]:
        parser.error("Để kiểm thử chính thức, đặt --checkout trước tên bước.")

    script_root = args.checkout.resolve() if args.checkout else REFERENCE
    script = script_root / "scripts" / STEPS[args.step]
    return subprocess.run(
        [sys.executable, str(script), *args.arguments],
        cwd=ROOT,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
