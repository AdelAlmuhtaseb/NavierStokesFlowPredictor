"""Ensemble accuracy and uncertainty on a test split.

Loads several checkpoints (e.g. the seeds trained by run_benchmark.py), then reports:
  * mean error of single members vs the error of the ensemble mean,
  * whether the ensemble's spread predicts its error (Spearman correlation, error in most vs least uncertain fifth),
  * whether spread flags non-airfoil / out-of-range shapes (AUROC, same probe as tools/ood_disagreement.py).
Writes results/ensemble_eval.csv.
  python src/ensemble_eval.py --checkpoints results/bench_full_b16_e100_s*.pt --data data/airfrans_test_g64.npz
"""
from __future__ import annotations
import argparse, csv, glob, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from src.evaluate_airfrans_test import relative_l2_by_sample
from ood_disagreement import load, run as ood_run

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoints", nargs="+", required=True); ap.add_argument("--data", default="data/airfrans_test_g64.npz")
    ap.add_argument("--out", default="results/ensemble_eval.csv"); ap.add_argument("--no-ood", action="store_true"); ap.add_argument("--ood-n", type=int, default=80)
    a = ap.parse_args(); paths = sorted({p for pat in a.checkpoints for p in (glob.glob(pat) or [pat])})
    if len(paths) < 2: sys.exit(f"Need at least two checkpoints, found {len(paths)}.")
    models = [load(p) for p in paths]; d = np.load(a.data, allow_pickle=True)
    X = torch.as_tensor(d["imgs"], dtype=torch.float32); Y = torch.as_tensor(d["fields"], dtype=torch.float32)
    if X.ndim == 3: X = X.unsqueeze(1)
    fluid = 1.0 - X[:, :1]
    with torch.inference_mode(): P = torch.stack([m(X) * s + mu for m, mu, s in models])      # (K, N, 3, H, W)
    single = np.stack([relative_l2_by_sample(P[k], Y, fluid).mean(1).numpy() for k in range(len(models))])   # (K, N)
    ens = P.mean(0); err = relative_l2_by_sample(ens, Y, fluid).mean(1).numpy()
    var = ((P - ens) ** 2).mean(0); num = (var * fluid).flatten(2).sum(2); den = ((ens ** 2) * fluid).flatten(2).sum(2).clamp_min(1e-12)
    unc = (num / den).sqrt().mean(1).numpy()                                                    # relative ensemble spread per sample
    rho = float(spearmanr(unc, err).statistic); k5 = max(len(err) // 5, 1); order = np.argsort(unc)
    rows = [("members", len(models)), ("test_samples", len(err)), ("single_model_mean_rel_l2", float(single.mean())), ("single_model_std_across_members", float(single.mean(1).std())),
            ("ensemble_mean_rel_l2", float(err.mean())), ("spearman_spread_vs_error", rho),
            ("error_lowest_uncertainty_fifth", float(err[order[:k5]].mean())), ("error_highest_uncertainty_fifth", float(err[order[-k5:]].mean()))]
    if not a.no_ood:
        for r in ood_run(models, a.ood_n):
            if not r[0].startswith("NACA airfoils"): rows.append((f"auroc_flag_{r[0]}", r[4]))
    for k, v in rows: print(f"{k:42s} {v:.4f}" if isinstance(v, float) else f"{k:42s} {v}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f: w = csv.writer(f); w.writerow(["metric", "value"]); w.writerows(rows)
    print("saved", a.out)
if __name__ == "__main__": main()
