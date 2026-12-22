from pathlib import Path
from collections import Counter
import csv
import json
import sys
import numpy as np

root = Path(sys.argv[1])
project = Path(__file__).resolve().parents[3]
mask_key = "himawari_all_bands_valid_mask"
per_band_key = "himawari_band_valid_mask"
with (project / "output/dataset/index.csv").open(newline="") as stream:
    groups = {}
    for row in csv.DictReader(stream):
        groups.setdefault(row["leakage_group_id"], row)
assert len(groups) == 4387
reference = None
band_reference = None
match_count = band_match_count = 0
signature_counts = Counter()
for row in groups.values():
    with np.load(project / row["npz_path"], allow_pickle=False) as npz:
        mask = npz[mask_key]
        per_band = npz[per_band_key]
    assert mask.shape == (256,256) and per_band.shape == (5,256,256)
    signature_counts[row["radar_signature"]] += 1
    assert np.array_equal(mask, per_band.all(axis=0))
    if reference is None:
        reference, band_reference = mask, per_band
    match_count += int(np.array_equal(mask, reference))
    band_match_count += int(np.array_equal(per_band, band_reference))

directory = project / "output/experiments/segment_geometry_20261110_cycle_20250801_0000"
indices = np.argwhere(~reference)
with np.load(directory/"mapping.npz", allow_pickle=False) as arr:
    mapping_same = np.array_equal(reference, arr["valid_output"])
    original_source_lines = arr["target_row0"][~reference] + 1
with (root/"missing_cells.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("target_row_zero_based", "target_column_zero_based", "estimated_source_line_one_based"))
    writer.writerows((int(y),int(x),float(line)) for (y,x), line in zip(indices, original_source_lines, strict=True))
report = {
    "unique_himawari_cycles": len(groups),
    "cycles_with_same_all_bands_mask": match_count,
    "cycles_with_same_per_band_masks": band_match_count,
    "missing_all_band_pixels": int(len(indices)),
    "missing_by_band_B08_B13_B14_B15_B16": [int((~band).sum()) for band in band_reference],
    "positions_on_outermost_edge": int(sum(y in (0,255) or x in (0,255) for y,x in indices)),
    "target_row_min_max": [int(indices[:,0].min()), int(indices[:,0].max())],
    "target_col_min_max": [int(indices[:,1].min()), int(indices[:,1].max())],
    "source_line_1_based_min_max": [float(original_source_lines.min()), float(original_source_lines.max())],
    "missing_within_two_source_lines_of_S04_S05_boundary": int(sum(abs(original_source_lines - 2200.5) <= 2)),
    "matches_geometry_study_B13_mask": bool(mapping_same),
}
(root/"missing_summary.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
