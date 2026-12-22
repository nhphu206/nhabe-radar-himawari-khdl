"""Evaluate the frozen Jan–Apr Small U-Net on the August 2025 archive, on CPU."""

import argparse
from collections import defaultdict
import json
from math import isclose, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import run_temporal_unet as run
from nhabe_forecasting.sequences import assemble_sequences, file_sha256, read_csv

ARCHIVE = run.DATA_ROOT / "output"
FROZEN = run.OUTPUT
RESULTS = FROZEN.parent / "august_temporal_unet"
TIMING = FROZEN.parent / "observation_timing"
CHECKPOINT = "671e20f9edb7a8ddcf649f078b5bf55bdcbdea8b8e599a019339fca7076a2ac0"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def august_sequences():
    index = ARCHIVE / "dataset/index.csv"
    audit = load(ARCHIVE / "audit/dataset_audit.json")
    rows = read_csv(index)
    assert audit["status"] == "PASS" and not audit["failures"]
    assert len(rows) == audit["audited_samples"] == len({r["sample_id"] for r in rows})
    assert {r["date"] for r in rows} == {f"202508{d:02d}" for d in range(1, 32)}
    timing = TIMING / "satellite_header_audit.csv"
    summary = load(TIMING / "pair_summary.json")
    assert file_sha256(index) == summary["provenance"]["index_sha256"]
    assert file_sha256(timing) == summary["artifact_sha256"][timing.name]
    headers = defaultdict(list)
    for h in read_csv(timing):
        headers[h["date"]].append(dict(h, source_key=h["path"]))
    sequences, info = assemble_sequences(
        run.DATA_ROOT, ARCHIVE, rows, {"supplementary": ["20250801", "20250831"]},
        31, monthly_headers=(timing, headers),
    )
    counts = info["counts"]["supplementary"]
    # The old audit covers a subset of cycles. Require full coverage for this run.
    if counts["with_history"] != len(sequences):
        raise ValueError(f"Check missing HSD timing, availability or arrays: {counts}")
    info.update(timing_sha256=file_sha256(timing), days_used=len({r["date"] for r in sequences}),
                satellite_cycles_used=len({r["satellite_cycle"] for r in sequences}))
    return sequences, info


def check_metrics(folder, rows):
    scores = read_csv(folder / "test_per_sequence.csv")
    metrics = load(folder / "test_metrics.json")
    assert [r["pair_id"] for r in scores] == [r["pair_id"] for r in rows]
    n = sum(int(r["shared_valid_pixels"]) for r in scores)
    assert n == metrics["valid_pixels_shared"] and len(scores) == metrics["test_sequences"]
    for name, key in (("small_unet", "unet"), ("persistence", "persistence")):
        for metric, power in (("mae", 1), ("rmse", 2)):
            total = sum(int(r["shared_valid_pixels"]) * float(r[f"{metric}_{key}_dbz"])**power
                        for r in scores if int(r["shared_valid_pixels"]))
            assert isclose((total/n)**(1/power), metrics[name][metric+"_dbz"], rel_tol=1e-10)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-trained-checkpoint", action="store_true",
                        help="Use the selected weights of your local Jan–Apr run instead of the report checkpoint.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if RESULTS.exists():
        raise FileExistsError(f"Refusing to replace an existing evaluation: {RESULTS}")
    training = load(FROZEN / "training_summary.json")
    reference = load(FROZEN / "test_metrics.json")
    provenance = training["provenance"]
    stats = FROZEN / "train_statistics.json"
    checkpoint = training["checkpoint_sha256"]
    if not args.use_trained_checkpoint and (checkpoint != CHECKPOINT or training["best_epoch"] != 37):
        raise ValueError("Report weights required. For a new training run use --use-trained-checkpoint.")
    assert training["best_epoch"] == reference["best_validation_epoch"]
    assert checkpoint == reference["checkpoint_sha256"] == file_sha256(FROZEN / "best.pt")
    assert file_sha256(stats) == provenance["training_statistics_sha256"]
    assert load(stats)["fit_split"] == "train" and list(run.CHANNELS) == provenance["tensor_channels"]
    assert file_sha256(FROZEN / "sequence_manifest.csv") == load(stats)["manifest_sha256"] == provenance["manifest_sha256"]
    assert file_sha256(Path(run.__file__)) == provenance["runner_sha256"]
    assert file_sha256(run.ROOT / "src/nhabe_forecasting/model.py") == provenance["model_source_sha256"]
    rows, audit = august_sequences()
    print("August eligibility", audit["counts"], flush=True)
    run.torch.set_num_threads(4)
    run.torch.set_num_interop_threads(1)
    with TemporaryDirectory(dir=RESULTS.parent) as tmp:
        out = Path(tmp) / "evaluation"
        out.mkdir()
        manifest = out / "sequence_manifest.csv"
        run.atomic_write_csv(manifest, rows, run.SEQUENCE_FIELDS)
        audit.update(manifest_sha256=file_sha256(manifest), training_statistics_sha256=file_sha256(stats),
                     checkpoint_sha256=checkpoint, report_checkpoint=(checkpoint == CHECKPOINT), device="cpu", numpy_version=run.np.__version__,
                     torch_version=str(run.torch.__version__), training_dates_utc=load(FROZEN / "data_audit.json")["split_dates_utc"])
        run.atomic_write_json(out / "data_audit.json", audit)
        # The original evaluator reads best.pt and writes its outputs in the same directory.
        (out / "best.pt").symlink_to(FROZEN / "best.pt")
        try:
            run.OUTPUT = out
            run.test([dict(r, split="test") for r in rows], load(stats)["fields"], training, run.torch.device("cpu"))
        finally:
            run.OUTPUT = FROZEN
            (out / "best.pt").unlink()
        metrics = check_metrics(out, rows)
        metrics.update(evaluation_role="supplementary_august_2025", per_sequence_check="PASS",
                       retrained=False, normalization_refit=False, days_used=audit["days_used"])
        run.atomic_write_json(out / "test_metrics.json", metrics)
        out.rename(RESULTS)
    daily_metrics(RESULTS)
    print("Verified", RESULTS)


def daily_metrics(folder):
    groups = defaultdict(list)
    for row in read_csv(folder / "test_per_sequence.csv"):
        groups[row["current_time_utc"][:10].replace("-", "")].append(row)
    daily = []
    for date, rows in sorted(groups.items()):
        n = sum(int(r["shared_valid_pixels"]) for r in rows)
        record = dict(date_utc=date, sequences=len(rows), shared_valid_pixels=n)
        for method in ("persistence", "unet"):
            for metric, power in (("mae", 1), ("rmse", 2)):
                key = f"{metric}_{method}_dbz"
                total = sum(int(r["shared_valid_pixels"]) * float(r[key])**power
                            for r in rows if int(r["shared_valid_pixels"]))
                record[key] = (total/n)**(1/power) if n else None
        daily.append(record)
    run.atomic_write_csv(folder / "daily_metrics.csv", daily, tuple(daily[0]))


if __name__ == "__main__":
    main()
