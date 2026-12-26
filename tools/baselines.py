"""Two baselines with no learning, scored on the official test split the same way as the models.

  mean field   : average training field (per cell, over the cases where that cell is fluid)
  nearest case : copy the most similar training case (angle, speed and shape)

Both use only the 640 cases the models trained on. The similarity rule was fixed before seeing any result.

Put this file in tools/ and run it from the repository root (no torch needed):
  py tools/baselines.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lift_surface import lift


def field_errors(pred, target, mask):
    """Relative L2 error over fluid cells for u, v, Cp (as in src/evaluate_airfrans_test.py)."""
    fluid = 1.0 - mask
    num = np.linalg.norm(((pred - target) * fluid).reshape(3, -1), axis=1)
    den = np.linalg.norm((target * fluid).reshape(3, -1), axis=1)
    return num / np.maximum(den, 1e-12)


def main():
    train = np.load(ROOT / "data/airfrans_train_g128.npz")
    test = np.load(ROOT / "data/airfrans_test_g128.npz")
    n_fit = int(0.8 * len(train["imgs"]))  # same training cases as src/train.py
    masks = train["imgs"][:n_fit, 0] > 0.5
    fields = train["fields"][:n_fit]
    params = train["params"][:n_fit]  # [speed, angle in degrees]

    total = np.zeros(fields.shape[1:], dtype=np.float64)
    count = np.zeros(masks.shape[1:], dtype=np.float64)
    for f, m in zip(fields, masks):
        total += f * ~m
        count += ~m
    mean_field = total / np.maximum(count, 1)

    with open(ROOT / "results/final_test_cases.csv", newline="", encoding="utf-8") as f:
        ref = {r["simulation"]: r for r in csv.DictReader(f)}

    scale = params.std(axis=0)
    rows = []
    for i, name in enumerate(str(x) for x in test["names"]):
        mask = test["imgs"][i, 0]
        speed, angle = test["params"][i]
        target = test["fields"][i]

        shape_diff = np.logical_xor(masks, mask > 0.5).sum(axis=(1, 2)).astype(float)
        distance = (
            ((params[:, 0] - speed) / scale[0]) ** 2
            + ((params[:, 1] - angle) / scale[1]) ** 2
            + (shape_diff / max(np.median(shape_diff), 1.0)) ** 2
        )
        j = int(np.argmin(distance))

        cfd = float(ref[name]["cfd_cl_pressure"])
        row = [name, cfd]
        # nearest case: its own pressure on its own shape and angle, i.e. copy its flow
        for pred, lift_mask, lift_angle in (
                (mean_field, mask, float(angle)),
                (fields[j], masks[j], float(params[j, 1]))):
            err = field_errors(pred, target, mask)
            row += [lift(pred[2], lift_mask, lift_angle, 0.5), lift(pred[2], lift_mask, lift_angle, 0.0), *err]
        rows.append(row)

    values = np.array([r[1:] for r in rows], dtype=float)
    cfd = values[:, 0]
    lines = [f"Official test split, {len(rows)} cases",
             f"{'baseline':16s}{'lift MAE w=0.5':>16s}{'lift MAE w=0':>14s}{'u':>9s}{'v':>9s}{'Cp':>9s}{'mean':>9s}"]
    for label, start in (("mean field", 1), ("nearest case", 6)):
        half, zero = values[:, start], values[:, start + 1]
        err = values[:, start + 2:start + 5].mean(axis=0) * 100
        lines.append(f"{label:16s}{np.abs(half - cfd).mean():16.4f}{np.abs(zero - cfd).mean():14.4f}"
                     f"{err[0]:8.2f}%{err[1]:8.2f}%{err[2]:8.2f}%{err.mean():8.2f}%")

    report = "\n".join(lines)
    print(report)
    (ROOT / "results/baselines_test_g128.txt").write_text(report + "\n", encoding="utf-8")
    with open(ROOT / "results/baselines_test_g128.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["simulation", "cfd_cl_pressure"]
        for b in ("mean", "nearest"):
            header += [f"{b}_cl_w0.5", f"{b}_cl_w0", f"{b}_err_u", f"{b}_err_v", f"{b}_err_cp"]
        w.writerow(header)
        w.writerows(rows)
    print("\nsaved results/baselines_test_g128.txt and .csv")


if __name__ == "__main__":
    main()
