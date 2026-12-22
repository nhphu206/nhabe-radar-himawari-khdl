from pathlib import Path
import json
import sys
import numpy as np
from satpy import DataQuery, Scene

project = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project / "src/02_tien_xu_ly"))

from nhabe_preprocessing.common_grid import build_common_grid
from nhabe_preprocessing.config import load_config, project_path
from nhabe_preprocessing.himawari import hsd_filename

directory = Path(sys.argv[1])
config = load_config()
settings = config["himawari"]
grid = build_common_grid(config)
date, cycle = "20250801", "0000"
root = project_path(config["paths"]["himawari_day01_root"]) / cycle
paths = [str(root / hsd_filename(date, cycle, "B13", seg)) for seg in ("04", "05")]
query = DataQuery(name="B13", calibration="brightness_temperature")
scene = Scene(reader=settings["reader"], filenames=paths)
scene.load([query])
masks = {}
values = {}
for reduce_data in (True, False):
    product = scene.resample(grid.area, datasets=[query], resampler=settings["resampler"],
                             radius_of_influence=settings["radius_of_influence_m"],
                             neighbours=settings["neighbours"], epsilon=settings["epsilon_m"],
                             fill_value=np.nan, reduce_data=reduce_data, unload=False)
    values[reduce_data] = np.asarray(product[query].compute().values, dtype=np.float32)
    masks[reduce_data] = np.isfinite(values[reduce_data])
    print("reduce_data", reduce_data, "missing", np.count_nonzero(~masks[reduce_data]), flush=True)
sample = project_path(config["paths"]["preprocessed_root"]) / "20250801/samples/NHB250801000007_RAWLTHU.npz"
with np.load(sample) as stored:
    assert np.array_equal(masks[True], stored["himawari_band_valid_mask"][1])
    assert np.array_equal(values[True], stored["himawari_bt"][1], equal_nan=True)
joint = masks[True] & masks[False]
stats = {
    "scope": "Only B13 of 01 Aug 2025 0000 UTC with S04/S05, same output grid and bilinear settings",
    "same_mask_as_production_with_reduce_data_true": True,
    "missing_with_reduction": int(np.count_nonzero(~masks[True])),
    "missing_without_reduction": int(np.count_nonzero(~masks[False])),
    "previously_missing_recovered": int(np.count_nonzero(~masks[True] & masks[False])),
    "max_abs_difference_on_common_valid_kelvin": float(np.max(np.abs(values[True][joint]-values[False][joint]))),
}
(directory/"reduction_comparison.json").write_text(json.dumps(stats,indent=2)+"\n")
print(json.dumps(stats,indent=2))
