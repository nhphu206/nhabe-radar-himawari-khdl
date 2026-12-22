"""Measure paired CAPPI coverage at three heights for all Nhà Bè August volumes."""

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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ALTITUDES = (1000, 2000, 3000)
RINGS_KM = ((0, 25), (25, 50), (50, 75), (75, 100), (100, 120), (120, 150), (150, 200))
METRICS = tuple(f"{lo}_{hi}_km" for lo, hi in RINGS_KM) + ("whole_grid",)
CONFIG_KEY = "grid_z_m_above_grid_origin"
AUGUST_DAYS = {f"202508{day:02}" for day in range(1, 32)}


def get_inputs(root, config):
    manifest = root / config["paths"]["inventory_root"] / "time_manifest.csv"
    radar_root = root / config["paths"]["radar_root"]
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    labels = {(row["date"], row["radar_filename"]): row["radar_signature"] for row in rows}
    if len(labels) != len(rows) or {day for day, _ in labels} != AUGUST_DAYS:
        raise ValueError("Duplicate radar entries or missing/unexpected day in time_manifest.csv")

    files = {(f"202508{path.parent.name}", path.name): path
             for path in radar_root.glob("*/*") if path.is_file() and ".RAW" in path.name}
    if set(files) != set(labels):
        raise ValueError(f"Inventory vs raw mismatch: "
                         f"{len(set(files) - set(labels))} extra, {len(set(labels) - set(files))} missing")
    counts = Counter(labels.values())
    if counts != {"A": 4458, "B": 4458} or len(labels) != config["expected_results"]["radar_volumes"]:
        raise ValueError(f"Unexpected input inventory: {counts}")
    inputs = []
    for (day, filename), path in sorted(files.items()):
        stat = path.stat()
        inputs.append((day, filename, labels[(day, filename)], str(path), stat.st_size, stat.st_mtime_ns))
    return inputs, manifest


def initialize_worker(config):
    from nhabe_preprocessing.common_grid import build_common_grid
    from nhabe_preprocessing.radar import classify_signature, extract_cappi, read_radar, scan_metadata
    import numpy as np
    from coverage_mapper import three_levels_without_masked_gates

    sys.dont_write_bytecode = True
    global STATE
    grid = build_common_grid(config)
    masks = tuple((grid.radius <= hi * 1000) & ((grid.radius > lo * 1000) if lo else True)
                  for lo, hi in RINGS_KM)
    STATE = config, grid, masks, np, read_radar, scan_metadata, classify_signature, extract_cappi, three_levels_without_masked_gates


def three_levels(radar, grid, config):
    """Apply the production Py-ART settings to the same three horizontal planes in one call."""
    import numpy as np
    import pyart

    settings = config["radar_processing"]
    target = config["grid"]
    x_limits = (float(grid.x.min()), float(grid.x.max()))
    y_limits = (float(grid.y.min()), float(grid.y.max()))
    result = pyart.map.grid_from_radars(
        (radar,),
        grid_shape=(len(ALTITUDES), *settings["grid_shape"][1:]),
        grid_limits=((ALTITUDES[0], ALTITUDES[-1]), y_limits, x_limits),
        fields=[config["radar"]["field"]],
        grid_origin=(target["center"]["latitude"], target["center"]["longitude"]),
        grid_origin_alt=float(radar.altitude["data"][0]),
        grid_projection=target["projection"],
        gridding_algo=settings["gridding_algo"],
        copy_field_dtypes=True,
        gatefilters=False,
        map_roi=True,
        weighting_function=settings["weighting_function"],
        toa=settings["toa_m"],
        roi_func=settings["roi_func"],
        constant_roi=None,
        z_factor=settings["z_factor"],
        xy_factor=settings["xy_factor"],
        min_radius=settings["min_radius_m"],
        h_factor=tuple(settings["h_factor"]),
        nb=settings["nb"],
        bsp=settings["bsp"],
        dist_factor=tuple(settings["dist_factor"]),
    )
    np.testing.assert_array_equal(result.z["data"], ALTITUDES)
    values = np.ma.asarray(result.fields[config["radar"]["field"]]["data"][:, ::-1])
    return np.asarray(values.filled(np.nan), dtype=np.float32)


def survey_volume(task):
    day, filename, expected_signature, source, size, mtime_ns, verify = task
    config, grid, masks, np, read_radar, scan_metadata, classify_signature, extract_cappi, compact_mapper = STATE
    t0 = time.perf_counter()
    p = Path(source)
    radar = read_radar(p)
    metadata = scan_metadata(radar)
    label = classify_signature(metadata, config)
    if label != expected_signature:
        raise ValueError(f"{filename}: metadata gives {label}, inventory gives {expected_signature}")
    levels = compact_mapper(radar, grid, config, ALTITUDES)
    counts_by_height = []
    if verify:
        reference = deepcopy(config)
        np.testing.assert_array_equal(levels, three_levels(radar, grid, config))
    for altitude, values in zip(ALTITUDES, levels):
        valid = np.isfinite(values)
        if verify:
            reference["radar_processing"][CONFIG_KEY] = altitude
            expected_values, expected_valid, _ = extract_cappi(radar, metadata, grid, reference)
            np.testing.assert_array_equal(valid, expected_valid, err_msg=f"{filename} {altitude} m")
            np.testing.assert_allclose(values[valid], expected_values[valid], atol=1e-3, rtol=0)
        counts = [int(np.count_nonzero(valid & mask)) for mask in masks]
        counts.append(int(np.count_nonzero(valid)))
        counts_by_height.append(counts)
    stat = p.stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, mtime_ns):
        raise RuntimeError(f"{filename}: input changed while it was being processed")
    return day, filename, label, counts_by_height, time.perf_counter() - t0


def record_task(task):
    try:
        day, filename, signature, counts, duration = survey_volume(task)
        return (day, filename, signature, json.dumps(counts), duration, None)
    except Exception as error:
        day, filename, signature, *_ = task
        return (day, filename, signature, None, None, f"{type(error).__name__}: {error}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def summarize(output, rows, context, config):
    import numpy as np
    from nhabe_preprocessing.common_grid import build_common_grid

    radius = build_common_grid(config).radius
    totals = [np.count_nonzero((radius <= hi * 1000) & ((radius > lo * 1000) if lo else True))
              for lo, hi in RINGS_KM] + [radius.size]
    counts = np.asarray([json.loads(row[3]) for row in rows], dtype=np.int32)
    groups = np.array([row[2] for row in rows])
    if counts.shape != (len(rows), len(ALTITUDES), len(METRICS)):
        raise ValueError("Unexpected count array shape")
    if (counts < 0).any() or (counts > np.array(totals)).any():
        raise ValueError("Coverage counted more or fewer cells than allowed")

    reference_path = Path(context["project"]) / "output/experiments/altitude_20261104_two_volumes/results.json"
    earlier = json.loads(reference_path.read_text(encoding="utf-8"))
    if earlier["configuration_sha256"] != context["config_sha256"]:
        raise ValueError("Earlier two-volume run has a different configuration")
    by_file = {row[1]: counts[i] for i, row in enumerate(rows)}
    for run in earlier["results"]:
        filename = earlier["inputs"][run["signature"]]["file"]
        prior = [ring["valid"] for ring in run["rings"]]
        observed = by_file[filename][ALTITUDES.index(run["height_m"]), :len(RINGS_KM)]
        if not np.array_equal(observed, prior):
            raise ValueError(f"Previous baseline mismatch for {filename} at {run['height_m']} m")

    with (output / "coverage_by_volume.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "radar_filename", "signature", "altitude_m", *METRICS])
        for i, (day, filename, signature, _, _, _) in enumerate(rows):
            for j, altitude in enumerate(ALTITUDES):
                writer.writerow([day, filename, signature, altitude, *counts[i, j]])

    results = []
    deltas = []
    for group in ("A", "B"):
        group_counts = counts[groups == group]
        for j, altitude in enumerate(ALTITUDES):
            for k, metric in enumerate(METRICS):
                values = 100.0 * group_counts[:, j, k] / totals[k]
                q1, median, q3 = np.quantile(values, [.25, .50, .75], method="linear")
                results.append({
                    "signature": group, "altitude_m": altitude, "metric": metric,
                    "n_volumes": len(values), "cells_per_volume": int(totals[k]),
                    "median_percent": float(median), "q1_percent": float(q1), "q3_percent": float(q3),
                    "mean_percent": float(values.mean()), "nonempty_volumes": int(np.count_nonzero(values)),
                })
        for j, altitude in enumerate(ALTITUDES[1:], start=1):
            for k, metric in enumerate(METRICS):
                difference = group_counts[:, 0, k] - group_counts[:, j, k]
                deltas.append({
                    "signature": group, "altitude_vs_1000_m": altitude, "metric": metric,
                    "higher_1000_m": int(np.count_nonzero(difference > 0)),
                    "equal": int(np.count_nonzero(difference == 0)),
                    "lower_1000_m": int(np.count_nonzero(difference < 0)),
                    "median_difference_percentage_points": float(100.0 * np.median(difference) / totals[k]),
                })
    summary = {
        **context, "status": "PASS", "processed_volumes": len(rows),
        "height_runs": len(rows) * len(ALTITUDES),
        "counts_by_signature": {label: int(np.count_nonzero(groups == label)) for label in ("A", "B")},
        "metric_intervals_km": RINGS_KM, "boundary": "first ring 0 <= r <= 25; later low < r <= high",
        "coverage_by_volume_csv_sha256": sha256(output / "coverage_by_volume.csv"),
        "reproduced_reference_two_volumes": True,
        "statistics": results, "paired_comparisons": deltas,
    }
    write_json(output / "results.json", summary)
    plot(output, summary, len(rows))


def plot(output, summary, n_volumes):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 3.5))
    colors = ("#145786", "#9b4a0e", "#277567")
    rings = [f"{lo}–{hi}" for lo, hi in RINGS_KM]
    pos = np.arange(len(rings))
    for ax, group in zip(axes, ("A", "B")):
        n = summary["counts_by_signature"][group]
        ax.set_title(f"Signature {group} · {n:,} volume".replace(",", "."))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(pos, rings, rotation=32, ha="right")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.25)
        for height, color, marker in zip(ALTITUDES, colors, ("o", "s", "^")):
            stats = [row for row in summary["statistics"]
                     if row["signature"] == group and row["altitude_m"] == height]
            stats_by_ring = {row["metric"]: row for row in stats}
            medians = [stats_by_ring[k]["median_percent"] for k in METRICS[:-1]]
            ax.plot(pos, medians, marker=marker, linewidth=1.8, markersize=4, color=color,
                    label=f"CAPPI {height // 1000} km")
    axes[0].set_ylabel("Trung vị tỷ lệ ô hợp lệ (%)")
    fig.supxlabel("Vành khoảng cách đến trạm Nhà Bè (km)", y=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .015))
    fig.subplots_adjust(left=.095, right=.98, top=.87, bottom=.34, wspace=.13)
    fig.savefig(output / "cappi_altitude_coverage_august2025.pdf", bbox_inches="tight", dpi=220)
    fig.savefig(output / "cappi_altitude_coverage_august2025.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Project containing configs/, src/, and data/raw/")
    parser.add_argument("--output", required=True, type=Path, help="Separate experiment directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", type=int, default=0, help="Test N volume files only, separate output")
    args = parser.parse_args()
    if args.workers < 1 or args.pilot < 0:
        parser.error("workers must be positive and pilot nonnegative")
    root = args.root.resolve()
    output = args.output.resolve()
    authorized_output = root / "output/experiments"
    if not (output.is_relative_to(authorized_output) or output.is_relative_to(Path("/private/tmp"))):
        parser.error("Use a new directory under output/experiments or /private/tmp")
    sys.path.insert(0, str(root / "src/02_tien_xu_ly"))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    from nhabe_preprocessing.config import load_config
    import pyart

    config_file = root / "configs/pipeline.yaml"
    config = load_config(config_file)
    if pyart.__version__ != "2.2.5":
        raise RuntimeError(f"Unexpected Py-ART version {pyart.__version__}")
    tasks, manifest = get_inputs(root, config)
    if args.pilot:
        tasks = tasks[:args.pilot]
    checked = set()
    selected_tasks = []
    for task in tasks:
        day, _, group, *_ = task
        key = (day, group)
        selected_tasks.append((*task, key not in checked))
        checked.add(key)
    tasks = selected_tasks
    output.mkdir(parents=True, exist_ok=True)
    context = {
        "project": str(root), "input_days": sorted({t[0] for t in tasks}), "volume_count": len(tasks),
        "input_inventory_sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
        "manifest_sha256": sha256(manifest), "config_sha256": sha256(config_file),
        "experiment_sha256": sha256(Path(__file__).resolve()),
        "source_sha256": {name: sha256(root / "src/02_tien_xu_ly/nhabe_preprocessing" / name)
                          for name in ("config.py", "radar.py", "common_grid.py")},
        "pyart_version": pyart.__version__, "altitudes_m": ALTITUDES,
        "algorithm": "Py-ART 2.2.5 GateToGridMapper, three independent z levels, "
                     "skip already-masked reflectivity gates before projection",
        "reference_validated_by_day_and_signature": len(checked),
        "reference_check": "identical three-level arrays vs public grid_from_radars; also identical "
                           "valid masks and reflectivity within 0.001 dBZ vs separate production calls; "
                           "one file per signature/day",
        "coverage_mapper_sha256": sha256(Path(__file__).with_name("coverage_mapper.py")),
        "pilot": bool(args.pilot),
    }
    if (output / "provenance.json").exists():
        previous = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
        if json.dumps(previous, sort_keys=True) != json.dumps(context, sort_keys=True):
            raise ValueError("Experiment directory belongs to a different run")
    else:
        write_json(output / "provenance.json", context)

    with sqlite3.connect(output / "progress.sqlite3") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS volumes (
                   day TEXT NOT NULL, filename TEXT NOT NULL, signature TEXT NOT NULL,
                   counts TEXT, runtime REAL, error TEXT, PRIMARY KEY (day, filename))""")
        done = {(d, f) for d, f in db.execute("SELECT day, filename FROM volumes WHERE error IS NULL")}
        pending = [task for task in tasks if (task[0], task[1]) not in done]
        failures = 0
        start = time.perf_counter()
        print(f"Input volumes={len(tasks)} completed={len(done)} pending={len(pending)} workers={args.workers}", flush=True)
        if pending:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                                     initializer=initialize_worker, initargs=(config,)) as pool:
                for i, row in enumerate(pool.map(record_task, pending), start=1):
                    db.execute("INSERT OR REPLACE INTO volumes VALUES (?, ?, ?, ?, ?, ?)", row)
                    if row[-1]:
                        failures += 1
                        print(f"ERROR {row[1]}: {row[-1]}", flush=True)
                    if i % 16 == 0 or i == len(pending):
                        db.commit()
                    if i == len(pending) or i % 48 == 0:
                        speed = i / (time.perf_counter() - start)
                        eta = ((len(pending) - i) / speed) / 60
                        print(f"Progress {len(done) + i}/{len(tasks)}  errors={failures}  "
                              f"{speed:.2f} volumes/s  ETA {eta:.1f} min", flush=True)
        rows = list(db.execute("SELECT * FROM volumes ORDER BY day, filename"))
    if len(rows) != len(tasks) or any(row[-1] for row in rows):
        raise SystemExit("Experiment is incomplete. See progress.sqlite3 and run log")
    if not args.pilot:
        if sha256(config_file) != context["config_sha256"]:
            raise RuntimeError("Configuration was changed during the run")
        summarize(output, rows, context, config)


if __name__ == "__main__":
    main()
