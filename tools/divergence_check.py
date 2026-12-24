"""How physically consistent are the predictions? Measures the discrete velocity divergence (zero for incompressible flow)
of the ground truth and of one or more checkpoints on a test split.   Writes results/divergence_check.csv.
  python tools/divergence_check.py --data data/airfrans_test_g64.npz --checkpoints results/bench_full_b16_e100_s0.pt ...
"""
from __future__ import annotations
import argparse, csv, glob, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
from ood_disagreement import load
from src.physics import divergence_stats

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/airfrans_test_g64.npz"); ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/divergence_check.csv")); a = ap.parse_args()
    d = np.load(a.data, allow_pickle=True); X = torch.as_tensor(d["imgs"], dtype=torch.float32); Y = torch.as_tensor(d["fields"], dtype=torch.float32)
    fluid = 1.0 - X[:, :1]; cell = 2.0 / (X.shape[-1] - 1)
    gt_abs, gt_rel = divergence_stats(Y, fluid, cell); rows = [["ground truth (grid-interpolated data)", float(gt_abs.mean()), float(gt_rel.mean())]]
    for p in sorted({q for pat in a.checkpoints for q in (glob.glob(pat) or [pat])}):
        m, mu, sd = load(p)
        with torch.inference_mode(): P = m(X) * sd + mu
        pa, pr = divergence_stats(P, fluid, cell); rows.append([Path(p).name, float(pa.mean()), float(pr.mean())])
    print(f"{'source':44s} {'mean |cell*div|':>16s} {'relative divergence':>20s}")
    for r in rows: print(f"{r[0]:44s} {r[1]:16.5f} {r[2]:20.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f: w = csv.writer(f); w.writerow(["source", "mean_abs_cell_divergence", "relative_divergence"]); w.writerows(rows)
    print("saved", a.out)
if __name__ == "__main__": main()
