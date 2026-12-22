"""Build chronological sequences and training statistics from the audited Jan–Apr archive."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from .normalization import BANDS, RunningMoments, file_sha256, valid_values
from .splits import split_for_time, utc_time


SPLITS = {
    "train": ["20250101", "20250228"],
    "validation": ["20250301", "20250331"],
    "test": ["20250401", "20250430"],
}
HISTORY_TOLERANCE = 5
RADAR_ROLES = ("current", "previous_10", "previous_20")
CHANNELS = (
    "radar_t_dbz", "radar_t_minus_10_dbz", "radar_t_minus_20_dbz", *BANDS,
    "radar_t_valid", "radar_t_minus_10_valid", "radar_t_minus_20_valid",
    "himawari_all_bands_valid",
)
RADAR_FIELDS = ("id", "npz_path", "json_path", "time_utc", "match_group")
SATELLITE_FIELDS = (
    "npz_path", "cycle", "nominal_time_utc", "latest_observation_end_utc",
    "latest_creation_utc", "timing_csv", "carrier_id",
)
SEQUENCE_FIELDS = (
    "pair_id", "date", "split", "input_cutoff_utc", "target_observation_start_utc",
    "target_midpoint_lead_seconds", "target_midpoint_lead_from_cutoff_seconds",
    "previous_10_offset_seconds", "previous_20_offset_seconds",
    *(f"{role}_{name}" for role in (*RADAR_ROLES, "target") for name in RADAR_FIELDS),
    *(f"satellite_{name}" for name in SATELLITE_FIELDS),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def closest(times: list[datetime], when: datetime) -> datetime | None:
    position = bisect_left(times, when)
    nearest = min(times[max(0, position-1):position+1],
                  key=lambda value: (abs(value - when), value))
    return nearest if abs((nearest - when).total_seconds()) <= HISTORY_TOLERANCE else None


def radar_fields(row: dict[str, str], prefix: str) -> dict[str, str]:
    return {
        f"{prefix}_id": row["sample_id"],
        f"{prefix}_npz_path": row["npz_path"],
        f"{prefix}_json_path": row["json_path"],
        f"{prefix}_time_utc": row["radar_representative_time_utc"],
        f"{prefix}_match_group": row["leakage_group_id"],
    }


def radar_times(project: Path, row: dict[str, str], date: str) -> tuple[datetime, datetime, datetime]:
    metadata = json.loads((project / row["json_path"]).read_text(encoding="utf-8"))
    start = utc_time(metadata["radar_observation_start_utc"])
    end = utc_time(metadata["radar_observation_end_utc"])
    midpoint = utc_time(metadata["radar_representative_time_utc"])
    assert (row["qc_status"] == "PASS" and metadata["radar_signature"] == row["radar_signature"]
            and metadata["radar_filename"] == row["radar_filename"]
            and metadata["grid_id"] == "NHB_AEQD_400KM_256"
            and metadata["band_order"] == list(BANDS)
            and start < midpoint < end and start + (end - start) / 2 == midpoint
            and utc_time(row["radar_representative_time_utc"]) == midpoint
            and midpoint.strftime("%Y%m%d") == date), row["sample_id"]
    return start, end, midpoint


def satellite_headers(path: Path, day: str) -> dict[str, tuple[datetime, datetime]]:
    return validate_satellite_headers(read_csv(path), day)


def validate_satellite_headers(rows: list[dict[str, str]], day: str) -> dict[str, tuple[datetime, datetime]]:
    files: dict[str, list[dict[str, str]]] = defaultdict(list)
    expected = {(band, segment) for band in BANDS for segment in ("04", "05")}
    for file in rows:
        cycle = file["cycle"]
        identity = (file["band"], file["segment"])
        suffix = f"HS_H09_{day}_{cycle}_{identity[0]}_FLDK_R20_S{identity[1]}10.DAT.bz2"
        assert (file["date"] == day and identity in expected and file["satellite"] == "Himawari-9"
                and file["observation_area"] == "FLDK" and int(file["observation_timeline"]) == int(cycle)
                and file["source_key"].endswith("/" + suffix)
                and len(file["header_through_block9_sha256"]) == 64
                and int(file["file_size_bytes"]) > 0), file
        files[cycle].append(file)
    result = {}
    for cycle, headers in files.items():
        assert len(headers) == 10 and {(h["band"], h["segment"]) for h in headers} == expected
        nominal = datetime.strptime(day + cycle, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        observation_ends, creation_times = [], []
        for h in headers:
            start = utc_time(h["observation_start_utc"])
            end = utc_time(h["observation_end_utc"])
            creation = utc_time(h["file_creation_utc"])
            assert nominal <= start <= end <= creation, h["source_key"]
            observation_ends.append(end)
            creation_times.append(creation)
        result[cycle] = max(observation_ends), max(creation_times)
    return result


def build_sequences(project: Path, archive: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = archive / "dataset/index.csv"
    all_rows = read_csv(index)
    audit = json.loads((archive / "audit/dataset_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["days_checked"] == audit["days_expected"] == 120
    assert len(all_rows) == audit["audited_samples"] == len({row["sample_id"] for row in all_rows})
    return assemble_sequences(project, archive, all_rows, SPLITS, 120)


def assemble_sequences(project: Path, archive: Path, all_rows: list[dict[str, str]],
                       splits: dict[str, list[str]], expected_days: int, *,
                       monthly_headers: tuple[Path, dict[str, list[dict[str, str]]]] | None = None
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the same time, history and availability checks to an audited archive."""
    index = archive / "dataset/index.csv"
    days = defaultdict(list)
    for row in all_rows:
        assert row["qc_status"] == "PASS" and row["radar_signature"] in {"A", "B"}
        assert row["leakage_group_id"] == f'{row["date"]}_{row["himawari_cycle"]}'
        days[row["date"]].append(row)
    assert len(days) == expected_days

    sequences = []
    transitions = {split: Counter() for split in splits}
    for day, daily_rows in sorted(days.items()):
        date = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        split = split_for_time(date, splits)
        assert split is not None
        totals = transitions[split]

        radar, periods, satellite = {}, {}, {}
        for row in daily_rows:
            cycle = row["himawari_cycle"]
            if cycle not in satellite or row["radar_signature"] == "A":
                satellite[cycle] = row
            if row["radar_signature"] == "A":
                start, end, midpoint = radar_times(project, row, day)
                assert midpoint not in radar
                radar[midpoint] = row
                periods[midpoint] = start, end
        if not radar:
            continue
        daily_folder = archive / "daily" / day
        if monthly_headers is None:
            timing_file = daily_folder / "hsd_file_timing.csv"
            timing = satellite_headers(timing_file, day)
        else:
            timing_file, headers = monthly_headers
            timing = validate_satellite_headers(headers[day], day)
        times = sorted(radar)
        totals["radar_a_inputs"] += len(times)

        for current in times:
            cutoff = periods[current][1]
            target = current + timedelta(minutes=10)
            if target not in radar or periods[target][0] <= cutoff:
                totals["excluded_no_exact_future_radar"] += 1
                continue
            totals["exact_target"] += 1
            wanted_10, wanted_20 = current - timedelta(minutes=10), current - timedelta(minutes=20)
            past_10, past_20 = closest(times, wanted_10), closest(times, wanted_20)
            if (past_10 is None or past_20 is None or past_20 >= past_10 or past_10 >= current
                    or periods[past_20][1] > periods[past_10][0]
                    or periods[past_10][1] > periods[current][0]):
                totals["excluded_no_chronological_history"] += 1
                continue
            totals["with_history"] += 1
            nominal = datetime.strptime(day + radar[current]["himawari_cycle"], "%Y%m%d%H%M")
            prior = nominal.replace(tzinfo=timezone.utc) - timedelta(minutes=10)
            cycle = prior.strftime("%H%M")
            if prior.date() != current.date() or cycle not in timing or cutoff.date() != current.date():
                totals["excluded_missing_h9_prior_same_day"] += 1
                continue
            end, created = timing[cycle]
            if max(end, created) > cutoff:
                totals["excluded_h9_after_cutoff"] += 1
                continue
            carrier = satellite.get(cycle)
            path = (project / carrier["npz_path"] if carrier else daily_folder / "satellite_only" / f"{cycle}.npz")
            if not path.is_file():
                totals["excluded_missing_h9_array"] += 1
                continue
            for radar_time in (past_20, past_10, current, target):
                assert (radar_time.date() == current.date() and split_for_time(radar_time, splits) == split
                        and (project / radar[radar_time]["npz_path"]).is_file())
            row = {
                "pair_id": radar[current]["sample_id"],
                "date": day, "split": split,
                "input_cutoff_utc": cutoff.isoformat(),
                "target_observation_start_utc": periods[target][0].isoformat(),
                "target_midpoint_lead_seconds": 600,
                "target_midpoint_lead_from_cutoff_seconds": (target - cutoff).total_seconds(),
                "previous_10_offset_seconds": (past_10 - wanted_10).total_seconds(),
                "previous_20_offset_seconds": (past_20 - wanted_20).total_seconds(),
                **radar_fields(radar[current], "current"),
                **radar_fields(radar[past_10], "previous_10"),
                **radar_fields(radar[past_20], "previous_20"),
                **radar_fields(radar[target], "target"),
                "satellite_npz_path": str(path.relative_to(project)),
                "satellite_cycle": f"{day}_{cycle}",
                "satellite_nominal_time_utc": prior.isoformat(),
                "satellite_latest_observation_end_utc": end.isoformat(),
                "satellite_latest_creation_utc": created.isoformat(),
                "satellite_timing_csv": str(timing_file.relative_to(project)),
                "satellite_carrier_id": carrier["sample_id"] if carrier else f"{day}_{cycle}",
            }
            sequences.append(row)
            totals["eligible_sequences"] += 1

    assert len({row["pair_id"] for row in sequences}) == len(sequences)
    for split, counts in transitions.items():
        assert counts["radar_a_inputs"] == counts["eligible_sequences"] + sum(
            total for kind, total in counts.items() if kind.startswith("excluded_")
        ), split
        assert counts["eligible_sequences"] > 0
    assert len(sequences) == sum(counts["eligible_sequences"] for counts in transitions.values())
    return sequences, {
        "source_index_rows": len(all_rows), "source_radar_a_rows": sum(t["radar_a_inputs"] for t in transitions.values()),
        "source_index_sha256": file_sha256(index), "split_dates_utc": splits,
        "history_nominal_offsets_seconds": [-1200, -600, 0],
        "history_tolerance_seconds": HISTORY_TOLERANCE, "target_lead_seconds": 600,
        "forecast_cutoff": "end_of_current_radar_volume",
        "satellite_timing_rule": "previous nominal cycle; all ten file observation ends and creation times <= cutoff",
        "satellite_availability_scope": "archived header timestamps", "same_utc_day": True,
        "channels_in_tensor_order": list(CHANNELS), "counts": {split: dict(t) for split, t in transitions.items()},
    }


def fit_statistics(project: Path, sequences: list[dict[str, Any]], manifest_sha256: str) -> dict[str, Any]:
    train = [row for row in sequences if row["split"] == "train"]
    radar_paths = sorted({row[f"{role}_npz_path"] for row in train for role in RADAR_ROLES})
    satellite_paths = sorted({row["satellite_npz_path"] for row in train})
    radar = RunningMoments()
    satellites = {band: RunningMoments() for band in BANDS}
    for source in radar_paths:
        with np.load(project / source, allow_pickle=False) as arrays:
            radar.update(valid_values(arrays["radar_reflectivity_dbz"], arrays["radar_data_valid_mask"],
                                      (256, 256)))
    for source in satellite_paths:
        with np.load(project / source, allow_pickle=False) as arrays:
            values, mask = arrays["himawari_bt"], arrays["himawari_band_valid_mask"]
            valid_values(values, mask, (5, 256, 256))
            assert np.array_equal(arrays["himawari_all_bands_valid_mask"], mask.all(axis=0))
            for band, field, valid in zip(BANDS, values, mask):
                satellites[band].update(field[valid])
    return {
        "schema_version": "nhabe-temporal-unet-training-statistics-v1", "fit_split": "train",
        "manifest_sha256": manifest_sha256, "training_rows": len(train),
        "unique_radar_input_frames": len(radar_paths), "unique_satellite_input_cycles": len(satellite_paths),
        "fields": {"radar_reflectivity_dbz": radar.result("dBZ"),
                   **{band: values.result("K") for band, values in satellites.items()}},
    }
