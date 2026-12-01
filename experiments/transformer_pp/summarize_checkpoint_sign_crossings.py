"""Reproduce the compact ordinary-update and same-state sign measurements from native B200 outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def validate_sha(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def summarize(run: Path, parent: Path, artifacts: Path) -> list[dict]:
    cfg = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    validate_sha(parent / "config.yaml", cfg["parent_config_sha256"])
    updates = parent / cfg["training_updates_archive"]
    validate_sha(updates, cfg["training_updates_archive_sha256"])
    with np.load(updates) as optimizer:
        (index,) = np.flatnonzero(optimizer["steps"] == 7500)
        gradient_norm = float(optimizer["global_gradient_norm"][index])
        clip_scale = float(optimizer["clip_scale"][index])
    rows = []
    for replay in cfg["checkpoint_replays"]:
        step = replay["update"]
        ref = parent / replay["probe_archive"]
        validate_sha(ref, replay["probe_archive_sha256"])
        with np.load(ref) as reference, np.load(artifacts / f"measured_{step:06}.npz") as measured:
            if str(reference["train_batch_sha256"]) != replay["training_batch_sha256"]:
                raise ValueError(f"Different packed sequence batch at {step}")
            w0, w1 = measured["pre_w"], measured["post_w"]
            rms0, rms1 = measured["pre_rms"], measured["post_rms"]
            np.testing.assert_array_equal(w0, reference["train_first_token_native_weight_projection"])
            np.testing.assert_array_equal(rms0, reference["train_first_token_pre_output_rms"])
            if (w0.shape != (15, cfg["batch_size"], 14) or int(reference["pre_update_step"]) != step - 1
                    or not (reference["train_first_token_value_rms"] > 0).all()
                    or not (measured["post_value_rms"] > 0).all()
                    or not all(a.shape == w0.shape and np.isfinite(a).all() for a in (w0, w1, rms0, rms1))):
                raise ValueError(f"Invalid first-token measurements at {step}")
            flip = ((w0 < 0) & (w1 > 0)) | ((w0 > 0) & (w1 < 0))
            margin = np.minimum(rms0, rms1)
            saturated = margin >= cfg["saturation_floor_multiple"] * np.sqrt(cfg["rms_norm_eps"])
            row = dict(update=step, same_state=step == 6376,
                       packed_batch_sha256=replay["training_batch_sha256"], total=w0.size,
                       sequences=cfg["batch_size"], distinct_first_tokens=len(np.unique(measured["tokens"])),
                       sign_disagreements=int(np.count_nonzero(np.sign(w0) != np.sign(w1))),
                       flips=int(flip.sum()), saturated_both=int(saturated.sum()),
                       saturated_flips=int((saturated & flip).sum()),
                       saturation_floor_multiple=cfg["saturation_floor_multiple"],
                       equal_weights=int((w0 == w1).sum()), equal_rms=int((rms0 == rms1).sum()),
                       equal_weights_by_layer=(w0 == w1).sum(axis=(1, 2)).tolist(),
                       max_relative_weight_difference=float((abs(w1-w0) / np.maximum(abs(w0), 1e-8)).max()),
                       strongest_flip=None)
            if flip.any():
                idx = np.unravel_index(np.where(flip, margin, -1).argmax(), flip.shape)
                layer, sequence, head = map(int, idx)
                row["strongest_flip"] = dict(layer=layer, sequence=sequence, head=head,
                                             token_id=int(measured["tokens"][sequence]),
                                             weight_before=float(w0[idx]), weight_after=float(w1[idx]),
                                             rms_before=float(rms0[idx]), rms_after=float(rms1[idx]))
            if step == 7500:
                row.update(gradient_norm_pre_clip=gradient_norm, gradient_clip_scale=clip_scale)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, help="Directory containing the measured NPZ files")
    args = parser.parse_args()
    for row in summarize(args.run, args.parent, args.artifacts or args.run):
        print(json.dumps(row, sort_keys=True, allow_nan=False))
