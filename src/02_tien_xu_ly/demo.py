"""Đọc hai mẫu A/B minh họa cùng dùng một chu kỳ Himawari."""
import argparse
import json
from pathlib import Path

import numpy as np


SAMPLE_A = "NHB250802000008_RAWLUFC.npz"
SAMPLE_B = "NHB250802000303_RAWLUFG.npz"
SAMPLE_DIR = Path("output/preprocessed/20250802/samples")
ROW, COLUMN = 122, 144


def decimal(value, *, signed=False):
    """Hiển thị số thập phân theo cách viết trên slide."""
    return format(value, "+.2f" if signed else ".2f").replace(".", ",").replace("-", "−")


def read_sample(path):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    band = metadata["band_order"].index("B13")
    with np.load(path, allow_pickle=False) as arrays:
        radar = arrays["radar_reflectivity_dbz"]
        satellite = arrays["himawari_bt"]
        shapes = radar.shape, satellite.shape
        radar_pixel = radar[ROW, COLUMN], bool(arrays["radar_data_valid_mask"][ROW, COLUMN])
        b13_pixel = satellite[band, ROW, COLUMN], bool(arrays["himawari_band_valid_mask"][band, ROW, COLUMN])
    return metadata, shapes, radar_pixel, b13_pixel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", nargs="?", type=Path, help="Tệp NPZ của mẫu A, nằm cạnh mẫu B")
    args = parser.parse_args()
    path = args.npz
    if path is None:
        path = next((
            candidate
            for parent in Path(__file__).resolve().parents
            if (candidate := parent / SAMPLE_DIR / SAMPLE_A).is_file()
        ), None)
    if path is None or path.name != SAMPLE_A:
        parser.error(f"Hãy truyền đường dẫn đến {SAMPLE_A}.")
    other_path = path.with_name(SAMPLE_B)
    for file in (path, other_path, path.with_suffix(".json"), other_path.with_suffix(".json")):
        if not file.is_file():
            parser.error(f"Thiếu tệp {file}.")

    meta_a, shapes, radar_a, b13_a = read_sample(path)
    meta_b, _, radar_b, b13_b = read_sample(other_path)
    if meta_a["himawari_nominal_time_utc"] != meta_b["himawari_nominal_time_utc"] or b13_a != b13_b:
        parser.error("Hai mẫu phải dùng cùng ảnh B13 tại ô minh họa.")

    print(f"Ô [{ROW}, {COLUMN}] trên lưới chung")
    print(f"Kích thước mảng radar và Himawari  {shapes[0]} và {shapes[1]}")
    print(f"Radar A  {decimal(radar_a[0])} dBZ   |   Hợp lệ  {radar_a[1]}")
    print(f"Radar B  {decimal(radar_b[0])} dBZ   |   Hợp lệ  {radar_b[1]}")
    print(f"B13 dùng chung  {decimal(b13_a[0])} K   |   Hợp lệ  {b13_a[1]}")
    for label, meta in (("A", meta_a), ("B", meta_b)):
        delta = decimal(meta["signed_delta_seconds_himawari_minus_radar"], signed=True)
        print(f"delta_t {label} = {delta} s   |   {meta['radar_filename']}")
    print(f"Giờ Himawari tại Nhà Bè  {meta_a['himawari_local_nhabe_line_time_utc']}")


if __name__ == "__main__":
    main()
