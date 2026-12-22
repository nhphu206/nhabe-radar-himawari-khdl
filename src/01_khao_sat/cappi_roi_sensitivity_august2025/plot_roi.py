"""Validate exported experiment counts and draw the report figure from results.json."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import matplotlib.pyplot as plt
import numpy as np

default_run = Path(__file__).resolve().parents[3] / "output/experiments/cappi_roi_sensitivity_august2025"
run = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_run
result = json.loads((run / "results.json").read_text())
assert result["status"] == "PASS" and result["processed_volumes"] == 8916
assert result["counts_by_signature"] == {"A": 4458, "B": 4458}
assert result["equal_product_exact_arrays"] == 62
assert sum(result["direct_checks_by_candidate"].values()) == 62
assert result["baseline_matched_all_previous_volumes"]

def verify_file(name, expected):
    data = run / name
    assert hashlib.sha256(data.read_bytes()).hexdigest() == expected
    with data.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

full_coverage = verify_file("coverage_by_volume.csv", result["coverage_by_volume_csv_sha256"])
full_holdout = verify_file("holdout_by_volume.csv", result["holdout_by_volume_csv_sha256"])
coverage_groups = defaultdict(list)
holdout_groups = defaultdict(list)
for row in full_coverage:
    coverage_groups[row["signature"], row["candidate"]].append(row)
for row in full_holdout:
    holdout_groups[row["signature"], row["candidate"], row["metric"]].append(row)
assert len(full_coverage) == 44580 == len({(r["date"], r["radar_filename"], r["candidate"]) for r in full_coverage})
assert len(full_holdout) == 89160 == len({(r["date"], r["radar_filename"], r["candidate"], r["metric"]) for r in full_holdout})

coverage = {}
for item in result["coverage"]:
    signature, candidate, metric = item["signature"], item["candidate"], item["metric"]
    records = coverage_groups[signature, candidate]
    assert len(records) == 4458
    recomputed = 100 * median(int(r[metric]) for r in records) / item["cells_per_volume"]
    assert abs(recomputed - item["median_percent"]) < 1e-9
    coverage[signature, candidate, metric] = item
holdout = {}
for item in result["holdout"]:
    key = item["signature"], item["candidate"], item["metric"]
    records = holdout_groups[key]
    assert len(records) == 4458
    common = sum(int(row["shared_valid_gates"]) for row in records)
    eligible = sum(int(row["eligible_gates"]) for row in records)
    predicted = sum(int(row["predicted_gates"]) for row in records)
    assert common == item["shared_valid_gates"] and eligible == item["eligible_gates"]
    assert common > 0
    assert abs(sum(float(r["sum_absolute_error_dbz"]) for r in records) / common - item["mae_dbz"]) < 1e-9
    assert abs(100 * predicted / eligible - item["predicted_percent"]) < 1e-9
    holdout[key] = item

families = (
    ("0_25_km", ("min250", "base", "min1000"), ("250 m", "500 m", "1.000 m"),
     "Cận dưới ROI · 0–25 km"),
    ("25_100_km", ("angle05", "base", "angle2"), ("0,5°", "1°", "2°"),
     "Góc hiệu dụng · 25–100 km"),
)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(9.1, 5.1), sharey="row")
colors = ("#185785", "#9b4a13")

for column, (metric, candidates, names, title) in enumerate(families):
    axes[0, column].set_title(title, fontsize=12)
    for row in range(2):
        ax = axes[row, column]
        ax.set_xticks(range(3), names)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
        for group, shade, shift in zip(("A", "B"), colors, (-.19, .19)):
            if row == 0:
                values = [coverage[group, candidate, metric]["median_percent"] for candidate in candidates]
                decimals = 1
            else:
                values = [holdout[group, candidate, metric]["mae_dbz"] for candidate in candidates]
                decimals = 2
            bars = ax.bar(np.arange(3) + shift, values, width=.34, color=shade, label=f"Nhóm {group}")
            ax.bar_label(bars, [f"{value:.{decimals}f}".replace(".", ",") for value in values],
                         fontsize=8, padding=2.5)
        ax.margins(y=.16)
axes[0, 0].set_ylabel("Trung vị độ phủ (%)")
axes[1, 0].set_ylabel("Sai số MAE (dBZ)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.subplots_adjust(left=.10, right=.98, top=.93, bottom=.15, hspace=.34, wspace=.15)
for extension in ("pdf", "png"):
    fig.savefig(run / f"cappi_roi_sensitivity_august2025.{extension}", dpi=220,
                bbox_inches="tight", pad_inches=.12)
plt.close(fig)

for metric, candidates, names, _ in families:
    for label in ("A", "B"):
        for candidate, name in zip(candidates, names):
            cv = coverage[label, candidate, metric]
            v = holdout[label, candidate, metric]
            print(metric, label, candidate, name,
                  [round(cv[k], 4) for k in ("median_percent", "median_change_from_base_percentage_points")],
                  [round(v[k], 4) for k in ("mae_dbz", "predicted_percent")],
                  v["shared_valid_gates"], v["shared_valid_volumes"], flush=True)
print("Independent CSV verification and figure complete.")
