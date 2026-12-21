"""Does disagreement between trained models flag shapes the network was not trained on?

Uses two or more checkpoints (default: the two in results/). On (a) typical NACA four-digit airfoils and (b) non-airfoil
or out-of-range shapes it measures: mean over fluid cells of the standard deviation across models, relative to the spread
of the predicted field, averaged over u, v and Cp.  Writes results/ood_disagreement.csv.
Run:  python tools/ood_disagreement.py            (or --models a.pt b.pt c.pt ...)
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.models import UNet
from src.naca_data import inside

def load(path):
    try: c = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError: c = torch.load(path, map_location="cpu")
    m = UNet(in_ch=int(c["in_ch"]), out_ch=int(c["out_ch"]), base=int(c.get("base", 16))); m.load_state_dict(c["state"]); m.eval()
    return m, torch.as_tensor(c["mean"], dtype=torch.float32).reshape(1, 3, 1, 1), torch.as_tensor(c["std"], dtype=torch.float32).reshape(1, 3, 1, 1)

@torch.inference_mode()
def predict(model, mask, alpha, speed):
    m, mean, std = model; a = np.deg2rad(alpha)
    x = np.stack([mask, np.full_like(mask, np.cos(a)), np.full_like(mask, np.sin(a)), np.full_like(mask, speed / 100)]).astype("f4")
    return (m(torch.from_numpy(x)[None]) * std + mean)[0].numpy()

def disagreement(models, mask, alpha, speed):
    preds = np.stack([predict(m, mask, alpha, speed) for m in models]); fluid = mask < .5; mean = preds.mean(0); sd = preds.std(0)
    return float(np.mean([sd[c][fluid].mean() / (mean[c][fluid].std() + 1e-6) for c in range(3)]))

def shape_generators(rng):
    X, Y = np.meshgrid(np.linspace(-.5, 1.5, 64), np.linspace(-1, 1, 64))
    def naca(m, p, t): return inside(X[None], Y[None], np.array([m]), np.array([p if m > 0 else .4]), np.array([t]))[0].astype("f4")
    def airfoil():
        m = rng.integers(0, 7) / 100; return naca(m, rng.integers(2, 7) / 10 if m > 0 else .4, rng.integers(6, 16) / 100)
    def shape(kind):
        a = rng.uniform(2.5, 7)
        return {"rectangle": (abs(X - .5) <= .5) & (abs(Y) <= .5 / a), "ellipse": (((X - .5) / .5) ** 2 + (Y / (.5 / a)) ** 2) <= 1,
                "diamond": (abs(X - .5) / .5 + abs(Y) / (.5 / a)) <= 1, "wedge": (X >= 0) & (X <= 1) & (abs(Y) <= (1 - X) * .5 / a)}[kind].astype("f4")
    return {"NACA airfoils (typical)": airfoil, "rectangle": lambda: shape("rectangle"), "ellipse": lambda: shape("ellipse"),
            "diamond": lambda: shape("diamond"), "wedge": lambda: shape("wedge"),
            "NACA 0040 (very thick)": lambda: naca(0, .4, .40), "camber 12% (above 9%)": lambda: naca(.12, .4, .12)}

def run(models, n, seed=5):
    rng = np.random.default_rng(seed); groups = shape_generators(rng); rows = []
    scores = {k: np.array([disagreement(models, g(), rng.uniform(-5, 15), rng.uniform(20, 90)) for _ in range(n if k.startswith("NACA airfoils") else max(n // 2, 10))]) for k, g in groups.items()}
    base = scores["NACA airfoils (typical)"]
    for k, v in scores.items():
        auc = float("nan") if k.startswith("NACA airfoils") else float(np.mean([(x > base).mean() + .5 * (x == base).mean() for x in v]))
        rows.append([k, len(v), round(float(np.median(v)), 4), round(float(np.percentile(v, 90)), 4), round(auc, 3)])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[str(ROOT / "results/unet_airfrans_g64_b32_e300.pt"), str(ROOT / "results/unet_airfrans_g64.pt")])
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--out", default=str(ROOT / "results/ood_disagreement.csv"))
    args = ap.parse_args()
    if len(args.models) < 2: sys.exit("Need at least two checkpoints.")
    rows = run([load(p) for p in args.models], args.n)
    for r in rows: print(f"{r[0]:26s} n={r[1]:3d}  median disagreement {r[2]:.3f}   AUROC vs typical airfoils: {r[4]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["group", "n", "median_disagreement", "p90_disagreement", "auroc_vs_airfoils", f"models={len(args.models)}"]); w.writerows([r + [""] for r in rows])
    print("saved", args.out)
if __name__ == "__main__": main()
