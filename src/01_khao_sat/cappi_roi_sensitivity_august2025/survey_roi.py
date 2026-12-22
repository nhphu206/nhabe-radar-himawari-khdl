"""Run a paired sensitivity analysis of Py-ART's dist_beam parameters."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import time

os.environ.setdefault("PYART_QUIET", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True

SETTINGS = (
    ("base", 500, 1.0, 1.0),
    ("min250", 250, 1.0, 1.0),
    ("min1000", 1000, 1.0, 1.0),
    ("angle05", 500, 0.5, 1.0),
    ("angle2", 500, 2.0, 1.0),
)
RINGS = ((0, 25), (25, 50), (50, 75), (75, 100), (100, 120), (120, 150), (150, 200), (25, 100))
METRICS = [f"{lo}_{hi}_km" for lo, hi in RINGS] + ["whole_grid"]
VALIDATION_METRICS = ("0_25_km", "25_100_km")
ALTITUDE = 1000.0
MAX_HEIGHT_OFFSET = 200.0
MAX_HORIZONTAL_OFFSET = 625.0
RAY_INTERVAL = 5


def configure_imports(root):
    sys.path.insert(0, str(root / "src/02_tien_xu_ly"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cappi_altitudes_august2025"))


def change(config, setting):
    _, minimum, nb, bsp = setting
    modified = deepcopy(config)
    modified["radar_processing"].update(min_radius_m=minimum, nb=nb, bsp=bsp)
    return modified


def initialize_worker(root, config):
    configure_imports(root)
    import numpy as np
    from nhabe_preprocessing.common_grid import build_common_grid
    from pyart.map.gates_to_grid import _find_grid_params

    global STATE
    grid = build_common_grid(config)
    masks = [(grid.radius <= hi * 1000) & ((grid.radius > lo * 1000) if lo else True) for lo, hi in RINGS]
    masks.append(np.ones(grid.radius.shape, dtype=bool))
    shape = (1, *grid.radius.shape)
    limits = ((ALTITUDE, ALTITUDE), (float(grid.y.min()), float(grid.y.max())),
              (float(grid.x.min()), float(grid.x.max())))
    starts, steps = _find_grid_params(shape, limits)
    STATE = config, grid, masks, shape, starts, steps


def compact_mapper(points, context, setting):
    """Apply the same Py-ART mapper after projecting only unmasked reflectivity gates."""
    import numpy as np
    from pyart.map.gates_to_grid import GateToGridMapper, _parse_roi_func

    config, _, _, shape, starts, steps = STATE
    settings = config["radar_processing"]
    offsets, weighting, distance = context
    _, minimum, nb, bsp = setting
    roi = _parse_roi_func(settings["roi_func"], None, settings["z_factor"], settings["xy_factor"],
                          minimum, np.asarray(settings["h_factor"], dtype=np.float32), nb, bsp, offsets)
    x, y, z, reflectivity = points
    n = len(x)
    if n == 0:
        return np.full(shape[1:], np.nan, dtype=np.float32)
    sums = np.zeros((*shape, 1), dtype=np.float32)
    weights = np.zeros_like(sums)
    mapper = GateToGridMapper(shape, starts, steps, sums, weights)
    mapper.map_gates_to_grid(n, 1, z[None], y[None], x[None], reflectivity.reshape(1, n, 1),
                             np.zeros((1, n, 1), dtype=np.uint8),
                             np.zeros((1, n), dtype=np.uint8), roi, weighting, distance)
    weight = np.ma.masked_equal(weights[0, :, :, 0], 0)
    field = np.ma.array(sums[0, :, :, 0], mask=weight.mask) / weight
    return np.asarray(field[::-1].filled(np.nan), dtype=np.float32)


def survey(task):
    import numpy as np
    from nhabe_preprocessing.radar import read_radar, classify_signature, scan_metadata, extract_cappi
    from pyart.core.transforms import geographic_to_cartesian
    from pyart.map.gates_to_grid import _find_offsets, _detemine_cy_weighting_func

    config, grid, masks, _, _, _ = STATE
    day, filename, expected, source, size, mtime_ns, reference_index = task
    path = Path(source)
    scan = read_radar(path)
    metadata = scan_metadata(scan)
    signature = classify_signature(metadata, config)
    if signature != expected:
        raise ValueError(f"{filename}: expected {expected}, got {signature}")

    settings = config["radar_processing"]
    projection = config["grid"]["projection"]
    platform = scan.metadata.get("platform_id") or ""
    if any(word in platform.lower() for word in ("sacr", "sapr")):
        raise ValueError("Py-ART automatically overrides min_radius for this radar platform")
    if "_include_lon_0_lat_0" in projection:
        raise ValueError("Mapper requires explicit projection origin")
    origin_z = float(scan.altitude["data"][0])
    context = (_find_offsets((scan,), projection, origin_z),
               _detemine_cy_weighting_func(settings["weighting_function"]),
               np.asarray(settings["dist_factor"], dtype=np.float32))
    field = scan.fields[config["radar"]["field"]]["data"]
    keep = ~np.ma.getmaskarray(field)
    ray_index = np.nonzero(keep)[0]
    x, y = geographic_to_cartesian(scan.gate_longitude["data"][keep], scan.gate_latitude["data"][keep], projection)
    points = tuple(np.asarray(p, dtype=np.float32) for p in (
        x, y, scan.gate_altitude["data"][keep] - origin_z, np.ma.getdata(field)[keep]
    ))
    x, y, z, ref = points
    training = ray_index % RAY_INTERVAL != 0
    training_points = tuple(p[training] for p in points)

    # Use only native held-out gates close to the requested elevation and pixel centre.
    x_index = np.rint((x - grid.x[0]) / (grid.x[1] - grid.x[0])).astype(int)
    y_index = np.rint((y - grid.y[0]) / (grid.y[1] - grid.y[0])).astype(int)
    in_grid = (0 <= x_index) & (x_index < len(grid.x)) & (0 <= y_index) & (y_index < len(grid.y))
    x_index = np.clip(x_index, 0, len(grid.x) - 1)
    y_index = np.clip(y_index, 0, len(grid.y) - 1)
    near_cell = np.hypot(x - grid.x[x_index], y - grid.y[y_index]) <= MAX_HORIZONTAL_OFFSET
    samples = (~training) & np.isfinite(ref) & in_grid & near_cell & (np.abs(z - ALTITUDE) <= MAX_HEIGHT_OFFSET)
    yi, xi = y_index[samples], x_index[samples]
    measured = ref[samples]
    held_radius = grid.radius[yi, xi]
    held_masks = (held_radius <= 25000, (held_radius > 25000) & (held_radius <= 100000))

    all_counts = []
    predictions = []
    for i, candidate in enumerate(SETTINGS):
        mapped = compact_mapper(points, context, candidate)
        valid = np.isfinite(mapped)
        all_counts.append([int(np.count_nonzero(valid & m)) for m in masks])
        predictions.append(compact_mapper(training_points, context, candidate)[yi, xi])
        if reference_index == i:
            direct, direct_valid, _ = extract_cappi(scan, metadata, grid, change(config, candidate))
            np.testing.assert_array_equal(valid, direct_valid, err_msg=f"{filename} {candidate[0]} supports")
            np.testing.assert_allclose(mapped[valid], direct[valid], atol=1e-3, rtol=0,
                                       err_msg=f"{filename} {candidate[0]} values")
            first = compact_mapper(points, context, SETTINGS[0])
            equal_product = compact_mapper(points, context, ("same_angle", 500, 2.0, 0.5))
            np.testing.assert_array_equal(first, equal_product, err_msg=f"{filename} factor product")

    prediction_matrix = np.stack(predictions)
    valid_prediction = np.isfinite(prediction_matrix)
    shared = np.all(valid_prediction, axis=0)
    errors = np.abs(prediction_matrix - measured[None, :]).astype(np.float64)
    validation = {}
    for region, mask in zip(VALIDATION_METRICS, held_masks):
        common = shared & mask
        validation[region] = {
            "eligible": int(mask.sum()),
            "common_count": int(common.sum()),
            "predicted_counts": np.count_nonzero(valid_prediction & mask[None, :], axis=1).tolist(),
            "sum_absolute_errors": errors[:, common].sum(axis=1).tolist(),
        }
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, mtime_ns):
        raise RuntimeError(f"Raw input changed during processing: {filename}")
    return signature, {"counts": all_counts, "validation": validation, "direct_check": reference_index}


def record_task(task):
    started = time.perf_counter()
    day, filename, expected, *_ = task
    try:
        signature, metrics = survey(task)
        return day, filename, signature, json.dumps(metrics, allow_nan=False), time.perf_counter() - started, None
    except Exception as exc:
        return day, filename, expected, None, None, f"{type(exc).__name__}: {exc}"


def summarize(output, root, config, context, rows):
    import numpy as np
    from survey_cappi_altitudes import write_json, sha256
    initialize_worker(root, config)
    _, _, masks, *_ = STATE
    totals = [int(mask.sum()) for mask in masks]
    raw = [(row[0], row[1], row[2], json.loads(row[3])) for row in rows]
    counts_by_signature = Counter(row[2] for row in raw)
    assert counts_by_signature == {"A": 4458, "B": 4458}
    assert len({(d, f) for d, f, _, _ in raw}) == 8916

    altitude_reference = root / "output/experiments/cappi_altitudes_august2025/coverage_by_volume.csv"
    common_metrics = METRICS[:7] + ["whole_grid"]
    with altitude_reference.open(newline="", encoding="utf-8") as handle:
        reference = {(row["date"], row["radar_filename"], row["signature"]): [int(row[k]) for k in common_metrics]
                     for row in csv.DictReader(handle) if row["altitude_m"] == "1000"}
    assert len(reference) == len(raw)
    for day, filename, signature, payload in raw:
        baseline = payload["counts"][0]
        assert reference[day, filename, signature] == baseline[:7] + [baseline[-1]], filename

    comparison = Counter(SETTINGS[data["direct_check"]][0]
                         for _, _, _, data in raw if data["direct_check"] >= 0)
    assert sum(comparison.values()) == 62 and set(comparison) == {candidate[0] for candidate in SETTINGS}
    for a in raw:
        counts = np.asarray(a[3]["counts"])
        assert counts.shape == (len(SETTINGS), len(METRICS))
        assert ((counts >= 0) & (counts <= totals)).all()
    with (output / "coverage_by_volume.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "radar_filename", "signature", "candidate", "min_radius_m", "nb", "bsp", *METRICS])
        for day, filename, signature, data in raw:
            for i, setting in enumerate(SETTINGS):
                writer.writerow([day, filename, signature, *setting, *data["counts"][i]])
    with (output / "holdout_by_volume.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "radar_filename", "signature", "candidate", "metric", "eligible_gates",
                         "predicted_gates", "shared_valid_gates", "sum_absolute_error_dbz"])
        for day, filename, signature, data in raw:
            for region, measurement in data["validation"].items():
                for i, setting in enumerate(SETTINGS):
                    writer.writerow([day, filename, signature, setting[0], region, measurement["eligible"],
                                     measurement["predicted_counts"][i], measurement["common_count"],
                                     measurement["sum_absolute_errors"][i]])

    coverage = []
    holdout = []
    for signature in ("A", "B"):
        data_group = [data for _, _, label, data in raw if label == signature]
        arr = np.asarray([d["counts"] for d in data_group])
        for i, setting in enumerate(SETTINGS):
            for j, metric in enumerate(METRICS):
                change_values = arr[:, i, j] - arr[:, 0, j]
                coverage.append({
                    "signature": signature, "candidate": setting[0], "metric": metric,
                    "cells_per_volume": totals[j], "volumes": len(data_group),
                    "median_percent": float(100 * np.median(arr[:, i, j]) / totals[j]),
                    "median_change_from_base_percentage_points": float(100 * np.median(change_values) / totals[j]),
                    "volumes_with_changed_coverage": int(np.count_nonzero(change_values)),
                })
            for region in VALIDATION_METRICS:
                records = [d["validation"][region] for d in data_group]
                eligible = sum(item["eligible"] for item in records)
                predicted = sum(item["predicted_counts"][i] for item in records)
                common = sum(item["common_count"] for item in records)
                error_sum = sum(item["sum_absolute_errors"][i] for item in records)
                holdout.append({
                    "signature": signature, "candidate": setting[0], "metric": region,
                    "eligible_gates": eligible, "predicted_gates": predicted, "shared_valid_gates": common,
                    "shared_valid_volumes": sum(item["common_count"] > 0 for item in records),
                    "predicted_percent": 100 * predicted / eligible if eligible else None,
                    "mae_dbz": error_sum / common if common else None,
                })
    result = {
        **context, "status": "PASS", "processed_volumes": len(raw),
        "counts_by_signature": dict(counts_by_signature), "direct_checks_by_candidate": dict(comparison),
        "equal_product_exact_arrays": sum(comparison.values()),
        "baseline_matched_all_previous_volumes": True,
        "coverage_by_volume_csv_sha256": sha256(output / "coverage_by_volume.csv"),
        "holdout_by_volume_csv_sha256": sha256(output / "holdout_by_volume.csv"),
        "coverage": coverage, "holdout": holdout,
    }
    write_json(output / "results.json", result)
    print(f"Verified {len(raw)} volumes, {sum(comparison.values())} direct equivalence checks.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.pilot < 0:
        parser.error("Expected workers >= 1 and pilot >= 0")
    root, output = args.root.resolve(), args.output.resolve()
    if not (output.is_relative_to(root / "output/experiments") or output.is_relative_to(Path("/private/tmp"))):
        parser.error("Choose a separate experiment directory")
    configure_imports(root)
    from nhabe_preprocessing.config import load_config
    from survey_cappi_altitudes import get_inputs, sha256, write_json
    import pyart

    config_file = root / "configs/pipeline.yaml"
    config = load_config(config_file)
    settings = config["radar_processing"]
    if pyart.__version__ != "2.2.5" or settings["gridding_algo"] != "map_gates_to_grid":
        raise ValueError("Requires project configuration and Py-ART 2.2.5")
    baseline = (settings["min_radius_m"], settings["nb"], settings["bsp"], settings["grid_z_m_above_grid_origin"])
    if baseline != (500.0, 1.0, 1.0, ALTITUDE):
        raise ValueError(f"Unexpected baseline {baseline}")
    tasks, manifest = get_inputs(root, config)
    if args.pilot:
        tasks = tasks[:args.pilot]
    checked = set()
    selected = []
    for task in tasks:
        key = (task[0], task[2])
        direct = len(checked) % len(SETTINGS) if key not in checked else -1
        checked.add(key)
        selected.append((*task, direct))
    tasks = selected
    output.mkdir(parents=True, exist_ok=True)
    context = {
        "root": str(root), "expected_volumes": len(tasks), "config_sha256": sha256(config_file),
        "manifest_sha256": sha256(manifest), "script_sha256": sha256(Path(__file__).resolve()),
        "input_inventory_sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
        "pyart_version": pyart.__version__, "cappi_altitude_m": ALTITUDE,
        "settings": [{"candidate": n, "minimum_m": m, "nb": nb, "bsp": bsp, "phi_deg": nb*bsp}
                     for n, m, nb, bsp in SETTINGS],
        "holdout": {"excluded_ray_indices": "ray_index % 5 == 0", "height_offset_m": MAX_HEIGHT_OFFSET,
                    "horizontal_offset_m": MAX_HORIZONTAL_OFFSET, "regions": list(VALIDATION_METRICS),
                    "mae_support": "same gate predicted by all 5 variants, pooled across volumes"},
        "pilot": bool(args.pilot)
    }
    prior = output / "provenance.json"
    if prior.exists():
        if json.loads(prior.read_text(encoding="utf-8")) != context:
            raise ValueError("Resume requires identical code, configuration and input listing")
    else:
        write_json(prior, context)

    with sqlite3.connect(output / "progress.sqlite3") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS volumes (
            day TEXT, filename TEXT, signature TEXT, payload TEXT, duration REAL, error TEXT,
            PRIMARY KEY (day, filename))""")
        rows_done = set(db.execute("SELECT day, filename FROM volumes WHERE error IS NULL"))
        pending = [task for task in tasks if (task[0], task[1]) not in rows_done]
        error_count = 0
        started = time.perf_counter()
        print(f"PID={os.getpid()}; volumes={len(tasks)}; pending={len(pending)}; workers={args.workers}", flush=True)
        if pending:
            workers = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=workers,
                                     initializer=initialize_worker, initargs=(root, config)) as pool:
                for i, row in enumerate(pool.map(record_task, pending), 1):
                    db.execute("INSERT OR REPLACE INTO volumes VALUES (?, ?, ?, ?, ?, ?)", row)
                    if row[-1]:
                        error_count += 1
                        print(f"ERROR {row[1]}: {row[-1]}", flush=True)
                    if i % 16 == 0 or i == len(pending):
                        db.commit()
                    if i % 64 == 0 or i == len(pending):
                        speed = i / (time.perf_counter() - started)
                        print(f"{len(rows_done)+i}/{len(tasks)} errors={error_count} "
                              f"{speed:.2f} volume/s, ETA {(len(pending)-i)/speed/60:.1f} min", flush=True)
        rows = list(db.execute("SELECT * FROM volumes ORDER BY day, filename"))
    if len(rows) != len(tasks) or any(row[-1] is not None for row in rows):
        raise SystemExit("Incomplete experiment. See log and progress.sqlite3.")
    if not args.pilot:
        assert sha256(config_file) == context["config_sha256"]
        summarize(output, root, config, context, rows)


if __name__ == "__main__":
    main()
