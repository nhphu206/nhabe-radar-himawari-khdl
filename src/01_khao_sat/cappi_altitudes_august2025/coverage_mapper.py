"""Coverage-only gridding for Py-ART 2.2.5, skipping gates it would mask."""

import numpy as np
from pyart.core.transforms import geographic_to_cartesian
from pyart.map.gates_to_grid import (
    GateToGridMapper,
    _detemine_cy_weighting_func,
    _find_grid_params,
    _find_offsets,
    _parse_roi_func,
)


def three_levels_without_masked_gates(radar, grid, config, altitudes):
    settings = config["radar_processing"]
    target = config["grid"]
    if settings["gridding_algo"] != "map_gates_to_grid":
        raise ValueError("Coverage-only mapper expects the Py-ART gate-to-grid algorithm")
    if "_include_lon_0_lat_0" in target["projection"]:
        raise ValueError("Coverage-only mapper expects an explicit projection origin")
    platform = radar.metadata.get("platform_id") or ""
    if any(code in platform.lower() for code in ("sacr", "sapr")):
        raise ValueError("Py-ART overrides min_radius for this platform")
    if not np.allclose(np.diff(altitudes), np.diff(altitudes)[0], atol=0, rtol=0):
        raise ValueError("Coverage-only mapper expects equally spaced levels")
    shape = (len(altitudes), *settings["grid_shape"][1:])
    projection = target["projection"]
    altitude = float(radar.altitude["data"][0])
    limits = ((altitudes[0], altitudes[-1]),
              (float(grid.y.min()), float(grid.y.max())),
              (float(grid.x.min()), float(grid.x.max())))
    starts, steps = _find_grid_params(shape, limits)
    offsets = _find_offsets((radar,), projection, altitude)
    roi = _parse_roi_func(settings["roi_func"], None, settings["z_factor"], settings["xy_factor"],
                          settings["min_radius_m"], np.array(settings["h_factor"], dtype=np.float32),
                          settings["nb"], settings["bsp"], offsets)
    field = radar.fields[config["radar"]["field"]]["data"]
    # Py-ART's masked gates add neither reflectivity nor weight. Retain the original gate order.
    keep = ~np.ma.getmaskarray(field)
    size = np.count_nonzero(keep)
    if size == 0:
        return np.full(shape, np.nan, dtype=np.float32)
    x, y = geographic_to_cartesian(
        radar.gate_longitude["data"][keep], radar.gate_latitude["data"][keep], projection
    )
    z = radar.gate_altitude["data"][keep] - altitude
    sums = np.zeros((*shape, 1), dtype=np.float32)
    weights = np.zeros_like(sums)
    mapper = GateToGridMapper(shape, starts, steps, sums, weights)
    mapper.map_gates_to_grid(
        size, 1,
        z[np.newaxis, :].astype(np.float32),
        y[np.newaxis, :].astype(np.float32),
        x[np.newaxis, :].astype(np.float32),
        np.ma.getdata(field)[keep].astype(np.float32).reshape(1, size, 1),
        np.zeros((1, size, 1), dtype=np.uint8),
        np.zeros((1, size), dtype=np.uint8),
        roi,
        _detemine_cy_weighting_func(settings["weighting_function"]),
        np.array(settings["dist_factor"], dtype=np.float32),
    )
    weight = np.ma.masked_equal(weights[..., 0], 0)
    averaged = np.ma.array(sums[..., 0], mask=weight.mask) / weight
    return np.asarray(averaged[:, ::-1].filled(np.nan), dtype=np.float32)
