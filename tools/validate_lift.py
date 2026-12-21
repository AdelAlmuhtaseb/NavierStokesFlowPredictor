"""Check the lift coefficient integrated from the model's pressure field against thin-airfoil theory.
Writes results/lift_validation.csv.   Run:  python tools/validate_lift.py [--checkpoint results/xxx.pt]"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
from ood_disagreement import load, predict
from src.aero import THIN_AIRFOIL_SLOPE_PER_DEG as THEORY, lift_coefficient
from src.naca_data import inside
SHAPES = {"NACA 0012": (0, .4, .12), "NACA 2412": (.02, .4, .12), "NACA 4412": (.04, .4, .12), "NACA 0009": (0, .4, .09), "NACA 0021": (0, .4, .21)}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", default=str(ROOT / "results/unet_airfrans_g64_b32_e300.pt"))
    ap.add_argument("--speed", type=float, default=50.0); ap.add_argument("--out", default=str(ROOT / "results/lift_validation.csv")); a = ap.parse_args()
    model = load(a.checkpoint); X, Y = np.meshgrid(np.linspace(-.5, 1.5, 64), np.linspace(-1, 1, 64)); angles = np.arange(-5, 15.01, 2.5); rows = []
    for name, (m, p, t) in SHAPES.items():
        mask = inside(X[None], Y[None], np.array([m]), np.array([p if m > 0 else .4]), np.array([t]))[0].astype("f4")
        cl = np.array([lift_coefficient(predict(model, mask, float(al), a.speed), mask, float(al)) for al in angles])
        w = (angles >= -4) & (angles <= 8); slope, c0 = np.polyfit(angles[w], cl[w], 1)
        rows.append([name, round(float(slope), 4), round(float(slope / THEORY * 100), 1), round(float(c0), 3), *[round(float(np.interp(v, angles, cl)), 3) for v in (-5, 5, 10, 15)]])
        print(f"{name}: slope {slope:.3f}/deg = {slope / THEORY * 100:.0f}% of thin-airfoil theory ({THEORY:.3f}), Cl(0 deg) = {c0:+.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f: w_ = csv.writer(f); w_.writerow(["shape", "slope_per_deg", "percent_of_theory", "cl_at_0deg", "cl_m5", "cl_p5", "cl_p10", "cl_p15"]); w_.writerows(rows)
    print("saved", a.out)
if __name__ == "__main__": main()
