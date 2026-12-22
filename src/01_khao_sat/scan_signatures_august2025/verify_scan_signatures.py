"""Read each SIGMET file once and summarize the scan geometry for August 2025."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pyart

from nhabe_preprocessing.config import load_config
from nhabe_preprocessing.radar import classify_signature, read_radar, scan_metadata


def read_metadata(item):
    key, path, recorded_signature = item
    radar = read_radar(path)
    meta = scan_metadata(radar)
    meta["first_range_m"] = float(radar.range["data"][0])
    return key, recorded_signature, classify_signature(meta, config), meta


def initialize(config_path):
    global config
    config = load_config(config_path)


def distinct(values, key):
    return sorted({tuple(r[key]) if isinstance(r[key], list) else r[key] for r in values})


def leaf(rows):
    ray_counts = [r["nrays"] for r in rows]
    return {
        "volumes": len(rows),
        "scan_type": distinct(rows, "scan_type"),
        "nsweeps": distinct(rows, "nsweeps"),
        "ngates": distinct(rows, "ngates"),
        "gate_spacing_constant": distinct(rows, "gate_spacing_constant"),
        "gate_spacing_m": distinct(rows, "gate_spacing_m"),
        "first_range_m": distinct(rows, "first_range_m"),
        "max_range_m": distinct(rows, "max_range_m"),
        "fixed_angles_deg": distinct(rows, "fixed_angles_deg"),
        "fields": distinct(rows, "fields"),
        "ray_counts": {"minimum": min(ray_counts), "median": median(ray_counts), "maximum": max(ray_counts)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_path = root / "configs/pipeline.yaml"
    current = load_config(config_path)
    manifest = root / current["paths"]["inventory_root"] / "time_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    listed = {(r["date"], r["radar_filename"]): r["radar_signature"] for r in rows}
    days = {f"202508{d:02}" for d in range(1,32)}
    assert len(listed) == len(rows) and {d for d,_ in listed} == days

    radar_root = root / current["paths"]["radar_root"]
    sources = {(f"202508{p.parent.name}",p.name): p for p in radar_root.glob("*/*")
               if p.is_file() and ".RAW" in p.name}
    assert set(sources) == set(listed), "RAW directory and inventory differ"
    items = [(key, path, listed[key]) for key, path in sorted(sources.items())]

    start = perf_counter()
    print(f"Reading geometry for {len(items):,} RAW files with Py-ART {pyart.__version__}.", flush=True)
    groups = defaultdict(list)
    days_observed = defaultdict(Counter)
    mismatches = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(config_path,)) as pool:
        for n, (key, recorded, observed, metadata) in enumerate(pool.map(read_metadata, items, chunksize=16),1):
            if observed != recorded:
                mismatches.append({"date": key[0], "file": key[1], "recorded": recorded, "observed": observed})
            groups[observed].append(metadata)
            days_observed[key[0]][observed] += 1
            if n % 1000 == 0 or n == len(items):
                print(f"{n:,}/{len(items):,} files read ({perf_counter()-start:.1f} s)", flush=True)
    result = {
        "period": "2025-08",
        "pyart_version": pyart.__version__,
        "time_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "files_read": len(items),
        "groups": {group: leaf(meta) for group,meta in sorted(groups.items())},
        "daily_counts": {d: dict(sorted(c.items())) for d,c in sorted(days_observed.items())},
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["groups"], indent=2), flush=True)


if __name__ == "__main__":
    main()
