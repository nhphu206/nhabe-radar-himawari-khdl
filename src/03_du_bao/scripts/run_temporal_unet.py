#!/usr/bin/env python3
"""Train and test one Small U-Net on the January–April 2025 sequences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, default_collate

from _bootstrap import DATA_ROOT, ROOT
from nhabe_forecasting.dataset import _read_radar, _read_satellite
from nhabe_forecasting.final_evaluation import relative_reduction
from nhabe_forecasting.model import SmallUNet2D, trainable_parameter_count
from nhabe_forecasting.normalization import file_sha256
from nhabe_forecasting.sequences import (
    CHANNELS, RADAR_ROLES, SEQUENCE_FIELDS, build_sequences, fit_statistics, read_csv,
)
from nhabe_forecasting.training import (
    TRAINING_CONFIG, choose_device, evaluate_forecast, load_model_checkpoint, make_optimizer,
    save_model_checkpoint, seed_everything, train_one_epoch,
)
from nhabe_preprocessing.io_utils import atomic_write_csv, atomic_write_json, atomic_write_npz


ARCHIVE = DATA_ROOT / "output/2025_01_04"
OUTPUT = DATA_ROOT / "output/forecasting/jan_apr_temporal_unet"
SEED = TRAINING_CONFIG["seed"]
SETUP = {
    "model": "Small U-Net 2D", "base_channels": 16, "input_channels": len(CHANNELS),
    "batch_size": TRAINING_CONFIG["official"]["batch_size"],
    "max_epochs": TRAINING_CONFIG["official"]["max_epochs"],
    "early_stopping_patience": TRAINING_CONFIG["official"]["early_stopping_patience"],
    "minimum_improvement_rmse_dbz": TRAINING_CONFIG["official"]["minimum_improvement_rmse_dbz"],
    "selection_metric": "validation_rmse_dbz_on_common_valid_radar_pixels",
    "optimizer": TRAINING_CONFIG["optimizer"], "seed": SEED,
    "learning_rate": TRAINING_CONFIG["learning_rate"], "weight_decay": TRAINING_CONFIG["weight_decay"],
    "gradient_clip_norm": TRAINING_CONFIG["gradient_clip_norm"],
    "loss": "masked_mse_target_valid_normalized", "tensor_channels": list(CHANNELS),
}


class SequenceDataset(Dataset):
    """Load model channels from existing sample files, keeping physical arrays read-only."""

    def __init__(self, rows, fields, split):
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No sequences for {split}")
        self.fields = fields
        radar = fields["radar_reflectivity_dbz"]
        self.mean, self.std = float(radar["mean"]), float(radar["std"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        radars = [_read_radar(DATA_ROOT / row[f"{role}_npz_path"], self.mean, self.std)
                  for role in RADAR_ROLES]
        satellite, _, h9_mask = _read_satellite(DATA_ROOT / row["satellite_npz_path"], self.fields)
        target, target_mask = _read_radar(DATA_ROOT / row["target_npz_path"], self.mean, self.std)
        current_mask = radars[0][1]
        channels = [value for value, _ in radars] + list(satellite)
        channels.extend(mask for _, mask in radars)
        channels.append(h9_mask)
        inputs = np.stack(channels, dtype=np.float32)
        if inputs.shape != (12, 256, 256):
            raise ValueError(f"Unexpected model input shape {inputs.shape}")
        return {
            "inputs": torch.from_numpy(inputs),
            "target": torch.from_numpy(target[None]),
            "target_mask": torch.from_numpy(target_mask[None]),
            "input_radar_mask": torch.from_numpy(current_mask[None]),
            "pair_id": row["pair_id"],
            "input_time_utc": row["current_time_utc"],
            "target_time_utc": row["target_time_utc"],
        }


def collate(samples):
    batch = default_collate(samples)
    batch["inputs"] = batch["inputs"].contiguous(memory_format=torch.channels_last)
    return batch


def batches(dataset, *, epoch=None):
    generator = torch.Generator().manual_seed(SEED + epoch) if epoch is not None else None
    return DataLoader(dataset, batch_size=SETUP["batch_size"], shuffle=epoch is not None,
                      generator=generator, num_workers=0, collate_fn=collate)


def prepare():
    output = OUTPUT
    manifest, provenance, statistics = (
        output / "sequence_manifest.csv", output / "data_audit.json", output / "train_statistics.json",
    )
    if not all(path.is_file() for path in (manifest, provenance, statistics)):
        if (output / "training_state.pt").exists() or (output / "best.pt").exists():
            raise RuntimeError("Prepared data is missing from an existing training run")
        rows, audit = build_sequences(DATA_ROOT, ARCHIVE)
        atomic_write_csv(manifest, rows, SEQUENCE_FIELDS)
        audit["manifest_sha256"] = file_sha256(manifest)
        atomic_write_json(provenance, audit)
        print("Sequence audit", audit["counts"], flush=True)
        stats = fit_statistics(DATA_ROOT, rows, audit["manifest_sha256"])
        atomic_write_json(statistics, stats)

    audit = json.loads(provenance.read_text(encoding="utf-8"))
    stats = json.loads(statistics.read_text(encoding="utf-8"))
    if file_sha256(manifest) != audit["manifest_sha256"] or audit["manifest_sha256"] != stats["manifest_sha256"]:
        raise ValueError("Manifest provenance differs from the training statistics")
    if file_sha256(ARCHIVE / "dataset/index.csv") != audit["source_index_sha256"]:
        raise ValueError("Source index changed after the sequence audit")
    rows = read_csv(manifest)
    return rows, audit, stats["fields"], file_sha256(statistics)


def new_model(device):
    return SmallUNet2D(len(CHANNELS)).to(device=device, memory_format=torch.channels_last)


def smoke(rows, fields, device):
    train = SequenceDataset(rows, fields, "train")
    validation = SequenceDataset(rows, fields, "validation")
    seed_everything(SEED)
    model = new_model(device)
    optimizer = make_optimizer(model, TRAINING_CONFIG)
    before = next(model.parameters()).detach().clone()
    loss = train_one_epoch(model, batches(Subset(train, range(8))), optimizer, device,
                           SETUP["gradient_clip_norm"])
    val = evaluate_forecast(model, batches(Subset(validation, range(8))), device, train.std)
    assert not torch.equal(next(model.parameters()).detach().cpu(), before.cpu())
    atomic_write_json(OUTPUT / "smoke.json", {
        "status": "PASS", "device": str(device), "input_shape": [12, 256, 256],
        "output_shape": [1, 256, 256], "parameters": trainable_parameter_count(model),
        "train_examples": 8, "validation_examples": 8, "normalized_training_loss": loss,
        "validation": val, "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    })
    print(f"Smoke PASS on {device}, train loss {loss:.4f}", flush=True)


def save_state(path, state):
    partial = path.with_suffix(".pt.part")
    torch.save(state, partial)
    partial.replace(path)


def train(rows, audit, fields, stats_hash, device):
    train_data = SequenceDataset(rows, fields, "train")
    validation = SequenceDataset(rows, fields, "validation")
    evidence = {
        **SETUP, "manifest_sha256": audit["manifest_sha256"], "training_statistics_sha256": stats_hash,
        "train_sequences": len(train_data), "validation_sequences": len(validation),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__, "device": str(device),
        "model_source_sha256": file_sha256(ROOT / "src/nhabe_forecasting/model.py"),
        "runner_sha256": file_sha256(Path(__file__)),
    }
    last, best, training = (OUTPUT / "training_state.pt", OUTPUT / "best.pt", OUTPUT / "training_summary.json")
    if training.is_file():
        done = json.loads(training.read_text(encoding="utf-8"))
        if done["provenance"] != evidence or file_sha256(best) != done["checkpoint_sha256"]:
            raise ValueError("Completed training provenance does not match current settings")
        return done

    seed_everything(SEED)
    model = new_model(device)
    optimizer = make_optimizer(model, TRAINING_CONFIG)
    history = []
    best_epoch, best_rmse, stale = 0, float("inf"), 0
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if evidence != state["provenance"]:
            raise ValueError("Cannot resume training with a different runtime or dataset")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch, best_rmse, stale = state["best_epoch"], state["best_rmse"], state["stale"]
        print(f"Resuming after epoch {len(history)}", flush=True)

    validation_batches = batches(validation)
    for epoch in range(len(history)+1, SETUP["max_epochs"]+1):
        if stale >= SETUP["early_stopping_patience"]:
            break
        print(f"Epoch {epoch} started on {device}, fitting {len(train_data)} sequences", flush=True)
        loss = train_one_epoch(model, batches(train_data, epoch=epoch), optimizer, device,
                               SETUP["gradient_clip_norm"])
        metrics = evaluate_forecast(model, validation_batches, device, train_data.std)
        rmse = float(metrics["rmse_dbz_common_mask"])
        if rmse < best_rmse - SETUP["minimum_improvement_rmse_dbz"]:
            best_epoch, best_rmse, stale = epoch, rmse, 0
            save_model_checkpoint(best, model, "temporal_multimodal", epoch, metrics, evidence)
        else:
            stale += 1
        history.append({"epoch": epoch, "train_masked_normalized_mse": loss, **metrics,
                        "best_epoch_so_far": best_epoch, "epochs_without_improvement": stale})
        save_state(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "history": history, "best_epoch": best_epoch, "best_rmse": best_rmse,
                          "stale": stale, "provenance": evidence})
        atomic_write_csv(OUTPUT / "epochs.csv", history, tuple(history[0]))
        print(f"Epoch {epoch}: train MSE {loss:.5f}, validation RMSE {rmse:.4f} dBZ, best epoch {best_epoch}",
              flush=True)

    checkpoint = load_model_checkpoint(best)
    assert checkpoint["epoch"] == best_epoch and checkpoint["provenance"] == evidence
    result = {
        "status": "TRAINING_COMPLETE", "epochs": len(history), "best_epoch": best_epoch,
        "stopped_early": len(history) < SETUP["max_epochs"],
        "best_validation": checkpoint["validation"], "checkpoint_sha256": file_sha256(best),
        "trainable_parameters": trainable_parameter_count(model), "provenance": evidence,
    }
    atomic_write_json(training, result)
    return result


@torch.inference_mode()
def test(rows, fields, training, device):
    data = SequenceDataset(rows, fields, "test")
    checkpoint_path = OUTPUT / "best.pt"
    if file_sha256(checkpoint_path) != training["checkpoint_sha256"]:
        raise ValueError("Model checkpoint changed after validation")
    model = new_model(device)
    model.load_state_dict(load_model_checkpoint(checkpoint_path)["model_state_dict"])
    model.eval()
    records = []
    total = np.zeros(5, dtype=np.float64)   # valid pixels, two absolute sums, two squared sums
    total_target = 0
    target_squared = 0.0
    example = None
    for group in batches(data):
        pred = model(group["inputs"].to(device)).cpu().numpy()
        target = group["target"].numpy()
        persistence = group["inputs"][:, :1].numpy()
        current_mask = group["input_radar_mask"].numpy()
        target_mask = group["target_mask"].numpy()
        common_mask = current_mask & target_mask
        if pred.shape != target.shape or not np.isfinite(pred).all():
            raise ValueError("Test prediction is invalid")
        for i, pair in enumerate(group["pair_id"]):
            target_error = (pred[i][target_mask[i]].astype(np.float64) - target[i][target_mask[i]]) * data.std
            total_target += target_error.size
            target_squared += np.dot(target_error, target_error)
            mask = common_mask[i]
            count = int(mask.sum())
            error = (pred[i][mask].astype(np.float64) - target[i][mask]) * data.std
            base = (persistence[i][mask].astype(np.float64) - target[i][mask]) * data.std
            metrics = np.array([count, np.abs(error).sum(), np.abs(base).sum(),
                                np.dot(error,error), np.dot(base,base)], dtype=np.float64)
            total += metrics
            difference = lambda n, power: float((metrics[n] / count) ** power) if count else None
            records.append({
                "pair_id": pair, "current_time_utc": group["input_time_utc"][i],
                "target_time_utc": group["target_time_utc"][i], "shared_valid_pixels": count,
                "mae_unet_dbz": difference(1, 1), "rmse_unet_dbz": difference(3, .5),
                "mae_persistence_dbz": difference(2, 1), "rmse_persistence_dbz": difference(4, .5),
            })
            if example is None and count:
                history_dbz = group["inputs"][i, :3].numpy().copy() * data.std + data.mean
                history_dbz[~group["inputs"][i, 8:11].numpy().astype(bool)] = np.nan
                example = {
                    "radar_history_latest_first_dbz": history_dbz,
                    "forecast_dbz": pred[i, 0] * data.std + data.mean,
                    "target_dbz": np.where(target_mask[i,0], target[i,0] * data.std + data.mean, np.nan),
                    "common_valid_mask": mask[0], "pair_id": np.asarray(pair),
                    "current_time_utc": np.asarray(group["input_time_utc"][i]),
                    "target_time_utc": np.asarray(group["target_time_utc"][i]),
                }
    n, a, b, sq_a, sq_b = total
    if len(records) != len(data) or len({r["pair_id"] for r in records}) != len(data) or n <= 0 or total_target <= 0:
        raise ValueError("Test predictions do not cover the frozen partition")
    metrics = {
        "status": "PASS", "test_sequences": len(records), "valid_pixels_shared": int(n),
        "valid_pixels_shared_percent": float(100 * n / (len(data) * 256 * 256)),
        "zero_shared_pixel_sequences": sum(row["shared_valid_pixels"] == 0 for row in records),
        "small_unet": {"mae_dbz": float(a/n), "rmse_dbz": float(np.sqrt(sq_a/n))},
        "persistence": {"mae_dbz": float(b/n), "rmse_dbz": float(np.sqrt(sq_b/n))},
        "unet_rmse_target_valid_dbz": float(np.sqrt(target_squared / total_target)),
        "best_validation_epoch": training["best_epoch"], "checkpoint_sha256": training["checkpoint_sha256"],
        "relative_rmse_reduction_percent": relative_reduction(np.sqrt(sq_b/n), np.sqrt(sq_a/n)),
        "relative_mae_reduction_percent": relative_reduction(b/n, a/n),
        "test_domain": "finite current and target radar pixels shared by model and persistence",
    }
    atomic_write_csv(OUTPUT / "test_per_sequence.csv", records, tuple(records[0]))
    atomic_write_npz(OUTPUT / "prediction_example.npz", example)
    atomic_write_json(OUTPUT / "test_metrics.json", metrics)
    print("Test PASS", metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "run"])
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows, audit, fields, statistics_hash = prepare()
    print("Sequences", {name: stats["eligible_sequences"] for name, stats in audit["counts"].items()},
          flush=True)
    if args.stage == "prepare":
        return
    device = choose_device(args.device)
    if args.stage == "smoke":
        smoke(rows, fields, device)
        return
    if not (OUTPUT / "smoke.json").is_file():
        smoke(rows, fields, device)
    result = train(rows, audit, fields, statistics_hash, device)
    test(rows, fields, result, device)


if __name__ == "__main__":
    main()
