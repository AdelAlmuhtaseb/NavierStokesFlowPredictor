"""Compare lift methods on the VALIDATION cases. No training needed.

The current method uses Cp in the first fluid cell (cp1) as the wall pressure.
The new ones extrapolate to the wall with the next cell out (cp2): wall = cp1 + w * (cp1 - cp2)
  w = 0    current method
  w = 0.5  linear extrapolation to the cell face
  w = 1.0  stronger extrapolation

Put this file in tools/ and run it from the repository root:
  py tools/lift_surface.py
CFD reference values are read from a CSV that tools/lift_vs_cfd.py already saved.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEIGHTS = (0.0, 0.5, 1.0)


def lift(cp, mask, alpha_deg, w):
    cp = np.nan_to_num(np.asarray(cp, dtype=np.float64))
    body = np.asarray(mask) > 0.5
    h = 2.0 / (body.shape[0] - 1)
    fx = fy = 0.0
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        face = body & ~np.roll(body, (-dj, -di), (0, 1))
        cp1 = np.roll(cp, (-dj, -di), (0, 1))
        cp2 = np.roll(cp, (-2 * dj, -2 * di), (0, 1))
        cp2_is_body = np.roll(body, (-2 * dj, -2 * di), (0, 1))
        wall = np.where(cp2_is_body, cp1, cp1 + w * (cp1 - cp2))  # no second fluid cell: keep cp1
        pressure = wall[face].sum()
        fx -= pressure * h * di
        fy -= pressure * h * dj
    a = np.deg2rad(alpha_deg)
    return float(-fx * np.sin(a) + fy * np.cos(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/airfrans_train_g128.npz")
    ap.add_argument("--reference", default="results/lift_vs_cfd_unet_g128_s0_airfrans_train_g128.csv")
    ap.add_argument("--checkpoints", nargs="+",
                    default=[f"results/unet_g128_s{s}.pt" for s in (0, 1, 2)])
    args = ap.parse_args()

    import torch
    from src.models import UNet

    with open(args.reference, newline="") as f:
        cfd = {r["simulation"]: float(r["cfd_cl_pressure"]) for r in csv.DictReader(f)}

    d = np.load(args.data)
    imgs, fields, params, names = d["imgs"], d["fields"], d["params"], d["names"]
    cases = list(range(int(0.8 * len(imgs)), len(imgs)))  # validation set, as in src/train.py
    ref = np.array([cfd[str(names[i])] for i in cases])

    sources = {"true fields": [fields[i, 2] for i in cases]}
    for path in args.checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = UNet(in_ch=int(ck["in_ch"]), out_ch=int(ck["out_ch"]), base=int(ck.get("base", 16)))
        model.load_state_dict(ck["state"])
        model.eval()
        cps = []
        for i in cases:
            with torch.inference_mode():
                out = model(torch.as_tensor(imgs[i:i + 1])) * ck["std"] + ck["mean"]
            cps.append(out[0, 2].numpy())
        sources[Path(path).stem] = cps

    print(f"\n{len(cases)} validation cases: lift error against CFD pressure lift\n")
    print(f"{'source':20s}{'w':>5s}{'mean abs error':>16s}{'mean bias':>12s}")
    for label, cps in sources.items():
        for w in WEIGHTS:
            est = np.array([lift(cp, imgs[i, 0], float(params[i, 1]), w) for cp, i in zip(cps, cases)])
            print(f"{label:20s}{w:5.1f}{np.abs(est - ref).mean():16.4f}{(est - ref).mean():12.4f}")
        print()


if __name__ == "__main__":
    main()
