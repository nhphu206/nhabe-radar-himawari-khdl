"""Mở mã khảo sát dùng trong báo cáo theo từng nội dung."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent
SURVEYS = {
    "radar-ab": "scan_signatures_august2025/verify_scan_signatures.py",
    "block9": "block9_timing_august2025/audit_block9.py",
    "mien-luoi": "domain_extent_comparison_august2025/measure_extent.py",
    "do-cao-cappi": "cappi_altitudes_august2025/survey_cappi_altitudes.py",
    "doi-chieu-cappi": "cappi_altitudes_august2025/compare_cappi_altitudes.py",
    "roi": "cappi_roi_sensitivity_august2025/survey_roi.py",
    "segment": "segment_geometry_20261110_cycle_20250801_0000/geometry.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true", help="In mã của khảo sát đã chọn.")
    parser.add_argument("survey", choices=SURVEYS, help="Nội dung khảo sát.")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Đối số cho tệp khảo sát.")
    args = parser.parse_args()

    script = REFERENCE / SURVEYS[args.survey]
    if args.source:
        print(script.read_text(encoding="utf-8"), end="")
        return 0
    if not args.arguments:
        print(script)
        return 0
    if args.survey == "block9" and args.arguments == ["--help"]:
        print("Cách gọi: khaosat.py block9 THƯ_MỤC_KẾT_QUẢ")
        return 0

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT / "src/02_tien_xu_ly"), env.get("PYTHONPATH")))
    )
    return subprocess.run(
        [sys.executable, str(script), *args.arguments],
        cwd=ROOT,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
