#!/usr/bin/env python3
"""Download and preprocess January–April 2025, with durable daily checkpoints."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import yaml

import _bootstrap
from nhabe_preprocessing.common_grid import build_common_grid
from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.dataset import INDEX_FIELDS
from nhabe_preprocessing.himawari import cycle_files, resample_brightness_temperature
from nhabe_preprocessing.inventory import RADAR_INVENTORY_FIELDS, TIME_MANIFEST_FIELDS, build_time_manifest
from nhabe_preprocessing.io_utils import atomic_write_csv, atomic_write_json, atomic_write_npz, read_csv
from nhabe_preprocessing.preprocess import process_day
from nhabe_preprocessing.radar import inventory_row
from nhabe_preprocessing.validation import validate_sample_files

from h09_archive import collect_day_headers, download_day, previous_cycles

sys.path.append(str(_bootstrap.ROOT / "src/03_du_bao/src"))
from nhabe_forecasting.satellite_timing import read_header_timing


START, END = date(2025, 1, 1), date(2025, 4, 30)
PROJECT = _bootstrap.ROOT
ROOT = PROJECT / "output/2025_01_04"
STAGING = ROOT / "_hsd_staging"
INPUT_ROOT = PROJECT / "data/raw/radar"
TIMING_FIELDS = (
    "date", "cycle", "source_key", "band", "segment", "satellite", "observation_area",
    "observation_timeline", "observation_start_utc", "observation_end_utc",
    "file_creation_utc", "header_through_block9_sha256", "file_size_bytes",
)


def log(message):
    print(message, flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(day, daily):
    config = load_config(PROJECT / "configs/pipeline.yaml")
    config.pop("_config_path")
    # Keep the historical physical settings; only supply paths and the period of this run.
    config.update(
        scope="Radar Nhà Bè và Himawari-9 tháng 01–04/2025",
        processing_period={"start": "20250101", "end": "20250430"},
        require_two_radars_per_cycle=False,
        expected_results={},
    )
    config["paths"].update(
        radar_root=str(INPUT_ROOT / f"2025 Pro-Raw T{day[4:6]}"),
        himawari_staging_root=str(STAGING),
        inventory_root=str(daily),
        preprocessed_root=str(ROOT / "preprocessed"),
        dataset_root=str(ROOT / "dataset"),
        audit_root=str(ROOT / "audit"),
        header_cache_root=str(daily),
        himawari_download_reports_root=str(daily),
    )
    daily.mkdir(parents=True, exist_ok=True)
    path = daily / "pipeline.yaml"
    rendered = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    if path.is_file() and path.read_text(encoding="utf-8") != rendered:
        raise ValueError(f"{day}: saved configuration differs from current settings")
    if not path.is_file():
        temporary = daily / "pipeline.yaml.tmp"
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(path)
    return load_config(path)


def daily_inventory(day, daily, config):
    output = daily / "radar_inventory.csv"
    source = Path(config["paths"]["radar_root"]) / day[-2:]
    paths = sorted(source.glob("NHB*.RAW*"))
    if not paths:
        raise FileNotFoundError(f"No radar input in {source}")
    if output.is_file():
        rows = read_csv(output)
        if [row["radar_filename"] for row in rows] != [path.name for path in paths]:
            raise ValueError(f"Radar inputs changed for {day}")
        return rows
    rows = []
    for path in paths:
        try:
            row = inventory_row(path, config)
            if row["date"] != day:
                raise ValueError(f"Date in {path.name} does not match {day}")
            rows.append(row)
        except (OSError, ValueError, IndexError, EOFError, RuntimeError) as error:
            rows.append({"date": day, "radar_filename": path.name, "radar_path": str(path),
                         "signature": "UNREADABLE", "read_error": repr(error)})
    atomic_write_csv(output, rows, (*RADAR_INVENTORY_FIELDS, "read_error"))
    return rows


def timed_files(day, cycles, daily, config, by_name):
    records = []
    for cycle in sorted(cycles):
        for path in cycle_files(STAGING, day, cycle, config):
            row = read_header_timing(path)
            file = by_name[path.name]
            if row["band"] != file["band"] or f'S{row["segment"]}10' != file["segment"]:
                raise ValueError(f"Header identity differs from object key: {path.name}")
            records.append({"date": day, "cycle": cycle, "source_key": file["key"], **row})
    atomic_write_csv(daily / "hsd_file_timing.csv", records, TIMING_FIELDS)


def store_previous(day, extra_cycles, daily, config):
    if not extra_cycles:
        return
    grid = build_common_grid(config)
    for cycle in sorted(extra_cycles):
        bt, valid, all_valid = resample_brightness_temperature(STAGING, day, cycle, grid, config)
        if bt.shape != (5, 256, 256) or bt.dtype != np.float32 or not np.array_equal(np.isfinite(bt), valid):
            raise ValueError(f"Invalid resampled previous HSD {day}/{cycle}")
        atomic_write_npz(daily / "satellite_only" / f"{cycle}.npz", {
            "himawari_bt": bt, "himawari_band_valid_mask": valid,
            "himawari_all_bands_valid_mask": all_valid,
        })


def audit_day(day, daily, config, ready, summary):
    folder = ROOT / "preprocessed" / day
    rows = read_csv(folder / "manifest.csv") if ready else []
    selected = {row["radar_filename"]: row for row in ready}
    if len(rows) != len(selected) or {row["radar_filename"] for row in rows} != set(selected):
        raise ValueError(f"Selected radars differ from day output: {day}")
    index = []
    fingerprint_by_cycle = {}
    bytes_written = 0
    for row in rows:
        npz, json_path = project_path(row["npz_path"]), project_path(row["json_path"])
        info = validate_sample_files(npz, json_path, row["radar_filename"])
        cycle = row["himawari_cycle"]
        source = selected[row["radar_filename"]]
        if (info["radar_signature"] != source["radar_signature"]
                or cycle != source["matched_himawari_cycle"]
                or info["himawari_local_nhabe_line_time_utc"] != source["himawari_local_line_time_utc"]
                or abs(float(info["signed_delta_seconds_himawari_minus_radar"])) > 180):
            raise ValueError(f"Metadata and selected match disagree: {npz.name}")
        with np.load(npz, allow_pickle=False) as arrays:
            fingerprint = hashlib.sha256(arrays["himawari_bt"])
            fingerprint.update(arrays["himawari_band_valid_mask"])
            digest = fingerprint.digest()
            support = np.mean(arrays["radar_range_support_mask"])
            if support != {"A": 1.0, "B": 0.28173828125}[row["signature"]]:
                raise ValueError(f"Invalid range support mask: {npz.name}")
        if fingerprint_by_cycle.setdefault(cycle, digest) != digest:
            raise ValueError(f"Unequal satellite arrays with shared cycle {day}/{cycle}")
        bytes_written += npz.stat().st_size
        index.append({
            **row, "date": day, "radar_signature": info["radar_signature"],
            "leakage_group_id": f"{day}_{cycle}",
            "radar_representative_time_utc": info["radar_representative_time_utc"],
            "himawari_local_line_time_utc": info["himawari_local_nhabe_line_time_utc"],
            "qc_status": "PASS",
        })
    atomic_write_csv(daily / "index.csv", index, INDEX_FIELDS)
    groups = Counter(row["himawari_cycle"] for row in rows)
    return {**summary, "valid_samples": len(rows), "paired_himawari_cycles": len(groups),
            "single_radar_cycles": sum(amount == 1 for amount in groups.values()),
            "npz_bytes": bytes_written}


def clear_stage(day):
    folder = STAGING / day
    if folder.is_dir():
        # This date folder contains only transient downloads of this run.
        shutil.rmtree(folder)


def run_day(day):
    daily = ROOT / "daily" / day
    commit = daily / "audit.json"
    if commit.is_file():
        completed = read_json(commit)
        if completed.get("status") == "PASS":
            if not (daily / "index.csv").is_file():
                raise FileNotFoundError(daily / "index.csv")
            clear_stage(day)
            log(f"{day} already checked ({completed['valid_samples']} samples)")
            return completed
    # Restrict Dask's workers so multiple days fit in the machine's RAM.
    import dask
    with dask.config.set(scheduler="threads", num_workers=2):
        if shutil.disk_usage(ROOT).free < 12 * 1024 ** 3:
            raise OSError("Less than 12 GiB free before staging another day")
        config = settings(day, daily)
        # Keep any decode files left by an interrupted cycle inside its staging day.
        config["himawari"]["decode_temp_dir"] = str(STAGING / day)
        header_path = daily / "block9_headers.json"
        if not header_path.is_file():
            headers = asyncio.run(collect_day_headers(day, STAGING, config))
            atomic_write_json(header_path, headers)
        headers = read_json(header_path)
        radar = daily_inventory(day, daily, config)
        eligible = [row for row in radar if row["signature"] in ("A", "B")]
        timed = {row["cycle"] for row in headers["timings"]}
        matches = build_time_manifest(eligible, headers["timings"], config)
        matches.extend({"date": day, "radar_filename": row["radar_filename"],
                        "radar_signature": row["signature"],
                        "time_match_status": f"UNMATCHED_RADAR_{row['signature']}"}
                       for row in radar if row["signature"] not in ("A", "B"))
        matched = [row for row in matches if row["time_match_status"] == "MATCHED"]
        wanted = {row["matched_himawari_cycle"] for row in matched}
        previous = previous_cycles(matched) & timed
        requested = wanted | previous
        log(f"{day} inventory {len(radar)} RAW, {len(timed)} Block 9, downloading {len(requested)} cycles")
        records, missing = asyncio.run(
            download_day(day, requested, STAGING, config, daily / "downloads.json")
        )
        for row in matched:
            if row["matched_himawari_cycle"] in missing:
                row["time_match_status"] = "UNMATCHED_HSD_BAND_OR_SEGMENT_MISSING"
        ready = [row for row in matches if row["time_match_status"] == "MATCHED"]
        matches.sort(key=lambda row: row["radar_filename"])
        atomic_write_csv(daily / "time_manifest.csv", matches, TIME_MANIFEST_FIELDS)
        timing_by_name = {Path(row["key"]).name: row for row in records}
        timed_files(day, requested - missing, daily, config, timing_by_name)
        log(f"{day} HSD verified, processing {len(ready)} radar volumes")
        if ready:
            process_day(day, config)
        store_previous(day, previous - wanted - missing, daily, config)
        report = audit_day(day, daily, config, ready, {
            "status": "PASS", "date": day, "radar_files": len(radar),
            "radar_signatures": dict(Counter(row["signature"] for row in radar)),
            "time_match_counts": dict(Counter(row["time_match_status"] for row in matches)),
            "block9_cycles": len(timed), "usable_hsd_cycles": len(requested - missing),
            "incomplete_hsd_cycles": sorted(missing), "satellite_only_cycles": sorted(previous - wanted - missing),
            "hsd_files": sum(record["status"] != "FAILED" for record in records),
            "hsd_bytes": sum(record["size_bytes"] for record in records),
        })
        atomic_write_json(commit, report)
        clear_stage(day)
        log(f"{day} PASS: {report['valid_samples']} samples ({report['hsd_files']} HSD files)")
        return report


def dates(first, last):
    return [(first + timedelta(days=offset)).strftime("%Y%m%d")
            for offset in range((last - first).days + 1)]


def aggregate():
    planned = dates(START, END)
    done = [ROOT / "daily" / day for day in planned
            if (ROOT / "daily" / day / "audit.json").is_file()]
    summaries = [read_json(folder / "audit.json") for folder in done]
    index = [row for folder in done for row in read_csv(folder / "index.csv")]
    totals = {}
    for month in ("202501", "202502", "202503", "202504"):
        monthly = [row for row in summaries if row["date"].startswith(month)]
        samples = [row for row in index if row["date"].startswith(month)]
        outcomes = Counter()
        for report in monthly:
            outcomes.update(report["time_match_counts"])
        radar_count = sum(row["radar_files"] for row in monthly)
        if outcomes.total() != radar_count or outcomes["MATCHED"] != len(samples):
            raise ValueError(f"Inventory, time matching and index disagree for {month}")
        totals[month] = {
            "days_audited": len(monthly), "radar_files": radar_count,
            "valid_samples": len(samples), "match_outcomes": dict(outcomes),
            "signature_counts": dict(Counter(row["radar_signature"] for row in samples)),
            "hsd_files": sum(row["hsd_files"] for row in monthly),
        }
    complete = len(done) == len(planned)
    if len({row["sample_id"] for row in index}) != len(index):
        raise ValueError("Duplicate sample IDs across days")
    index.sort(key=lambda row: (row["radar_representative_time_utc"], row["sample_id"]))
    atomic_write_csv(ROOT / "dataset" / "index.csv", index, INDEX_FIELDS)
    atomic_write_json(ROOT / "audit" / "dataset_audit.json", {
        "status": "PASS" if complete else "IN_PROGRESS",
        "days_checked": len(done), "days_expected": len(planned), "months": totals,
        "audited_samples": len(index),
        "hsd_files": sum(row["hsd_files"] for row in summaries),
        "hsd_bytes": sum(row["hsd_bytes"] for row in summaries),
        "npz_bytes": sum(row["npz_bytes"] for row in summaries),
    })
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--end", type=date.fromisoformat, default=END)
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    if not (START <= options.start <= options.end <= END and 1 <= options.workers <= 4):
        parser.error("Select a date range in 2025-01 through 2025-04 and 1–4 workers")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".running.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        work = dates(options.start, options.end)
        failures = []
        with ProcessPoolExecutor(max_workers=options.workers) as pool:
            futures = {pool.submit(run_day, day): day for day in work}
            for future in as_completed(futures):
                day = futures[future]
                try:
                    future.result()
                except Exception as error:
                    failures.append({"date": day, "error": repr(error)})
                    log(f"{day} ERROR {error!r}")
                    traceback.print_exc()
                aggregate()
                atomic_write_json(ROOT / "audit" / "run_errors.json", {"errors": failures})
                if shutil.disk_usage(ROOT).free < 10 * 1024 ** 3:
                    for pending in futures:
                        pending.cancel()
                    raise OSError("Less than 10 GiB free on the run volume")
        if failures:
            raise RuntimeError(f"{len(failures)} days failed this run")


if __name__ == "__main__":
    main()
