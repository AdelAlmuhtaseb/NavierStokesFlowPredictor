"""Compare lift from the grid method with the CFD reference on the VALIDATION cases.

Two comparisons:
  true fields : lift computed from the gridded CFD data   -> error caused by the grid and lift method alone
  model       : lift computed from the network prediction -> error of the whole pipeline

Put this file in tools/ and run it from the repository root:
  python tools/lift_vs_cfd.py --limit 5     (quick check)
  python tools/lift_vs_cfd.py               (all validation cases)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/airfrans_train_g64.npz",
                    help="TRAINING split file; its last 20%% is the validation set")
    ap.add_argument("--checkpoint", default="results/unet_airfrans_g64_b32_e300.pt")
    ap.add_argument("--root", default="data/Dataset", help="raw AirfRANS data")
    ap.add_argument("--limit", type=int, default=0, help="use only this many cases (0 = all)")
    args = ap.parse_args()

    import airfrans as af
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from scipy.stats import spearmanr
    from src.aero import lift_coefficient
    from src.models import UNet

    d = np.load(args.data)
    imgs, fields, params, names = d["imgs"], d["fields"], d["params"], d["names"]
    cases = list(range(int(0.8 * len(imgs)), len(imgs)))  # same split as src/train.py
    if args.limit:
        cases = cases[:args.limit]

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet(in_ch=int(ck["in_ch"]), out_ch=int(ck["out_ch"]), base=int(ck.get("base", 16)))
    model.load_state_dict(ck["state"])
    model.eval()

    rows = []
    for k, i in enumerate(cases):
        name = str(names[i])
        mask = imgs[i, 0]
        alpha = float(params[i, 1])  # degrees
        with torch.inference_mode():
            out = model(torch.as_tensor(imgs[i:i + 1])) * ck["std"] + ck["mean"]
        pred = out[0].numpy()

        sim = af.Simulation(root=args.root, name=name)
        _, (cl, cl_pressure, _) = sim.force_coefficient(reference=True)

        rows.append([name, float(cl), float(cl_pressure),
                     lift_coefficient(fields[i], mask, alpha),
                     lift_coefficient(pred, mask, alpha)])
        print(f"{k + 1}/{len(cases)}", end="\r", flush=True)

    values = np.array([r[1:] for r in rows], dtype=float)
    cl, cl_p, grid, net = values.T

    print(f"\n{len(rows)} validation cases\n")
    print(f"{'comparison':38s}{'mean abs error':>16s}{'mean bias':>12s}{'Spearman':>11s}")
    for label, est, ref in (
            ("true fields vs CFD pressure lift", grid, cl_p),
            ("model vs CFD pressure lift", net, cl_p),
            ("model vs CFD total lift", net, cl),
            ("model vs true fields on the grid", net, grid)):
        rho = spearmanr(est, ref).statistic if len(rows) > 2 else float("nan")
        print(f"{label:38s}{np.abs(est - ref).mean():16.4f}{(est - ref).mean():12.4f}{rho:11.4f}")

    tag = f"{Path(args.checkpoint).stem}_{Path(args.data).stem}"
    out_csv = ROOT / f"results/lift_vs_cfd_{tag}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["simulation", "cfd_cl", "cfd_cl_pressure", "grid_cl_true_fields", "grid_cl_model"])
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, est, title in zip(axes, (grid, net), ("True fields on the grid", "Model prediction")):
        ax.scatter(cl_p, est, s=12)
        lim = [min(cl_p.min(), est.min()), max(cl_p.max(), est.max())]
        ax.plot(lim, lim, "k--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("CFD pressure lift coefficient")
        ax.set_ylabel("estimated lift coefficient")
    fig.tight_layout()
    fig.savefig(out_csv.with_suffix(".png"), dpi=150)
    print(f"\nsaved {out_csv} and {out_csv.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
