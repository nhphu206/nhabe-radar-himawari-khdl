"""Fetch B13 line times or stage the first day's HSD files outside read-only raw data."""
import argparse
import asyncio

import yaml

import _bootstrap  # noqa: F401
from h09_archive import collect_day_headers, download_day
from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.io_utils import atomic_write_csv, atomic_write_json, read_csv


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("headers", "first-day"))
    args = parser.parse_args()
    config = load_config()
    paths = config["paths"]
    cache = project_path(paths["header_cache_root"])
    staging = project_path(paths["himawari_staging_root"])
    if args.stage == "headers":
        timings = []
        for day in range(1, 32):
            date = f"202508{day:02d}"
            report = await collect_day_headers(date, staging, config)
            if not report["timings"]:
                raise RuntimeError(f"No usable headers on {date}")
            timings.extend(report["timings"])
            for timing in report["timings"]:
                atomic_write_json(cache / date / (timing["cycle"] + ".json"), {
                    "manifest": {"validation_status": "HEADER_VALID"}, "timing": timing,
                })
            print(date, len(report["timings"]), "valid headers", flush=True)
        dest = project_path(paths["inventory_root"]) / "himawari_line_times.csv"
        atomic_write_csv(dest, timings, tuple(timings[0]))
        return

    inventory = project_path(paths["inventory_root"])
    rows = read_csv(inventory / "time_manifest.csv")
    cycles = {r["matched_himawari_cycle"] for r in rows
              if r["date"] == "20250801" and r["time_match_status"] == "MATCHED"}
    if not cycles:
        raise ValueError("Missing August 1 matches")
    _, missing = await download_day("20250801", cycles, staging, config, inventory / "first_day.json")
    if missing:
        raise RuntimeError(f"Missing HSD cycles: {sorted(missing)}")
    # The historical workflow reads August 1 separately. Keep raw observations read-only.
    paths["himawari_day01_root"] = str(staging / "20250801")
    config.pop("_config_path")
    path = inventory / "august.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("Config for steps 03–09", path)


if __name__ == "__main__":
    asyncio.run(main())
