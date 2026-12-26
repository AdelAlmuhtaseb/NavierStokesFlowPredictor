"""FINAL evaluation on the official AirfRANS test split. Settings are locked: do not tune after seeing these numbers.

  final model : U-Net, 128 grid, base 16, 300 epochs, 3 seeds, surface weight w = 0.5
  also shown  : the same models with w = 0, and the original 64-grid app model

Put this file in tools/ next to lift_surface.py and run it from the repository root:
  py tools/final_test.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lift_surface import lift

FINAL = [f"results/unet_g128_e300_s{s}.pt" for s in (0, 1, 2)]
ORIGINAL = "results/unet_airfrans_g64_b32_e300.pt"


def main():
    import airfrans as af
    import torch
    from src.models import UNet

    d128 = np.load("data/airfrans_test_g128.npz")
    d64 = np.load("data/airfrans_test_g64.npz")
    names = [str(n) for n in d128["names"]]
    assert names == [str(n) for n in d64["names"]], "64 and 128 test files list different cases"
    n = len(names)

    cl, cl_p = np.empty(n), np.empty(n)
    for i, name in enumerate(names):
        _, (total, pressure, _) = af.Simulation(root="data/Dataset", name=name).force_coefficient(reference=True)
        cl[i], cl_p[i] = total, pressure
        print(f"reading CFD reference {i + 1}/{n}", end="\r", flush=True)

    def predict_cp(path, data):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = UNet(in_ch=int(ck["in_ch"]), out_ch=int(ck["out_ch"]), base=int(ck.get("base", 16)))
        model.load_state_dict(ck["state"])
        model.eval()
        imgs, cps = data["imgs"], []
        for i in range(len(imgs)):
            with torch.inference_mode():
                out = model(torch.as_tensor(imgs[i:i + 1])) * ck["std"] + ck["mean"]
            cps.append(out[0, 2].numpy())
        return cps

    def estimate(cps, data, w):
        imgs, params = data["imgs"], data["params"]
        return np.array([lift(cps[i], imgs[i, 0], float(params[i, 1]), w) for i in range(n)])

    columns = {"cfd_cl": cl, "cfd_cl_pressure": cl_p}
    columns["true_fields_g128_w0.5"] = estimate(d128["fields"][:, 2], d128, 0.5)
    columns["original_g64_w0"] = estimate(predict_cp(ORIGINAL, d64), d64, 0.0)
    for s, path in enumerate(FINAL):
        cps = predict_cp(path, d128)
        columns[f"final_s{s}_w0.5"] = estimate(cps, d128, 0.5)
        columns[f"final_s{s}_w0"] = estimate(cps, d128, 0.0)

    lines = [f"Official test split, {n} cases: lift coefficient error",
             f"{'method':26s}{'MAE vs pressure':>17s}{'MAE vs total':>15s}{'bias':>10s}{'Spearman':>11s}"]
    stats = {}
    for key, est in columns.items():
        if key.startswith("cfd"):
            continue
        stats[key] = (np.abs(est - cl_p).mean(), np.abs(est - cl).mean(),
                      (est - cl_p).mean(), spearmanr(est, cl_p).statistic)
        a, b, c, rho = stats[key]
        lines.append(f"{key:26s}{a:17.4f}{b:15.4f}{c:10.4f}{rho:11.4f}")
    lines.append("")
    for label, suffix in (("FINAL (w=0.5)", "w0.5"), ("final models, w=0", "w0")):
        mae = [stats[f"final_s{s}_{suffix}"][0] for s in range(3)]
        lines.append(f"{label}: MAE vs pressure lift = {np.mean(mae):.4f} +/- {np.std(mae, ddof=1):.4f} (3 seeds)")

    report = "\n".join(lines)
    print("\n\n" + report)
    (ROOT / "results/final_test_summary.txt").write_text(report + "\n", encoding="utf-8")
    with open(ROOT / "results/final_test_cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["simulation", *columns])
        w.writerows([name, *[float(v[i]) for v in columns.values()]] for i, name in enumerate(names))
    print("\nsaved results/final_test_summary.txt and results/final_test_cases.csv")


if __name__ == "__main__":
    main()
