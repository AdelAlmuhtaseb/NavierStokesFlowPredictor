"""Write REPORT.md from the result files. Every number comes from a CSV in results/; a section whose CSV does not
exist yet says how to produce it instead of showing a number.   python src/make_report.py"""
from __future__ import annotations
import csv, datetime as dt
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"

def rows(name):
    p = R / name
    if not p.exists(): return None
    with p.open(newline="") as f: return list(csv.DictReader(f))

def ms(vals, pct=True, d=2):
    v = np.asarray(vals, float) * (100 if pct else 1)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f} (single run)"

def benchmark():
    b = rows("benchmark.csv")
    if not b:
        return ("Not run yet. Reproduce with one command (needs the AirfRANS data; training takes a while):\n\n```\n"
                "python src/run_benchmark.py --tasks full reynolds aoa --seeds 0 1 2 --epochs 100 --base 16\npython src/make_report.py\n```\n")
    out = ["| Task | Seeds | Test sims | Relative L2, mean of u, v, Cp (%) | u (%) | v (%) | Cp (%) | Inference (ms/sample, batched) |", "|---|---|---|---|---|---|---|---|"]
    keyf = lambda r: (r["task"], float(r.get("div_weight") or 0))
    for t, dv in dict.fromkeys(keyf(r) for r in b):
        g = [r for r in b if keyf(r) == (t, dv)]
        out.append(f"| {t if dv == 0 else f'{t}, divergence penalty {dv:g}'} | {len(g)} | {g[0]['n_test']} | {ms([r['rel_l2_mean'] for r in g])} | {ms([r['rel_l2_u'] for r in g])} | "
                   f"{ms([r['rel_l2_v'] for r in g])} | {ms([r['rel_l2_cp'] for r in g])} | {ms([r['ms_per_sample'] for r in g], pct=False, d=3)} |")
    cfg = ", ".join(sorted({f"base width {r['base']} / {r['epochs']} epochs" for r in b}))
    return "\n".join(out) + f"\n\nMean ± standard deviation over seeds. U-Net configurations: {cfg}. Each model is trained on its task's training split only.\n"

def deployed():
    p = R / "e300_test.csv"
    if not p.exists(): return ""
    with p.open(newline="") as f: rws = [r for r in csv.reader(f) if r]
    m = next((r for r in rws if r[0] == "MEAN"), None)
    if not m: return ""
    n = sum(1 for r in rws[1:] if r[0] not in ("MEAN", "MEDIAN", "P90")); v = [float(x) * 100 for x in m[1:5]]
    s = (f"\n### Model used by the app\n`unet_airfrans_g64_b32_e300.pt` (a wider U-Net, base width 32, trained for longer; 300 epochs per its file name), "
         f"evaluated once on the same {n} official test simulations: mean relative L2 error **{v[3]:.2f}%** (u {v[0]:.2f}%, v {v[1]:.2f}%, Cp {v[2]:.2f}%). "
         "It differs from the benchmark models above in size and training length, so the two are not a like-for-like comparison.\n\n")
    c = rows("training_split_check.csv")
    if not c: s += "Training provenance not checked yet: run `python tools/verify_training_split.py`.\n"
    elif int(c[0]["matched_first_n"] or 0) > 0: s += (f"Training provenance (verified): the checkpoint's normalisation statistics equal those of the first {c[0]['matched_first_n']} simulations of the official "
                                                  "training split, so it was trained on those only and never saw a test simulation (`tools/verify_training_split.py`).\n")
    else: s += "Training provenance could not be verified: the checkpoint does not match any first-N prefix of the official training split, so this number should not be presented as an independent test result.\n"
    return s

def ensemble():
    e = rows("ensemble_eval.csv")
    if not e: return "Not run yet. After `run_benchmark.py` has trained several seeds:\n\n```\npython src/ensemble_eval.py --checkpoints results/bench_full_b16_e100_s*.pt --data data/airfrans_test_g64.npz\n```\n"
    m = {r["metric"]: float(r["value"]) for r in e}
    s = (f"{int(m['members'])} members, {int(m['test_samples'])} test simulations.\n\n| Quantity | Value |\n|---|---|\n"
         f"| Mean relative L2, single member (%) | {m['single_model_mean_rel_l2'] * 100:.2f} |\n| Mean relative L2, ensemble mean (%) | {m['ensemble_mean_rel_l2'] * 100:.2f} |\n"
         f"| Spearman correlation, ensemble spread vs error | {m['spearman_spread_vs_error']:.2f} |\n| Error in the most certain fifth of cases (%) | {m['error_lowest_uncertainty_fifth'] * 100:.2f} |\n"
         f"| Error in the least certain fifth of cases (%) | {m['error_highest_uncertainty_fifth'] * 100:.2f} |\n")
    au = [(k.replace('auroc_flag_', ''), v) for k, v in m.items() if k.startswith("auroc_flag_")]
    if au: s += "\nAUROC for flagging out-of-distribution shapes by ensemble spread (0.5 = chance, 1 = perfect):\n\n| Shape | AUROC |\n|---|---|\n" + "\n".join(f"| {k} | {v:.2f} |" for k, v in au) + "\n"
    return s

def ood():
    o = rows("ood_disagreement.csv")
    if not o: return "Not run yet: `python tools/ood_disagreement.py`.\n"
    k = [c for c in o[0] if c.startswith("models=")]; nm = k[0].split("=")[1] if k else "2"
    t = "| Shape group | Samples | Median disagreement | 90th percentile | AUROC vs typical airfoils |\n|---|---|---|---|---|\n"
    t += "\n".join(f"| {r['group']} | {r['n']} | {float(r['median_disagreement']):.3f} | {float(r['p90_disagreement']):.3f} | " + ("n/a" if r['auroc_vs_airfoils'] in ("nan", "") else f"{float(r['auroc_vs_airfoils']):.2f}") + " |" for r in o)
    return (f"Disagreement between {nm} checkpoints (std across models over fluid cells, relative to the predicted field's spread), "
            "on ordinary NACA four-digit airfoils versus shapes the network was not trained on.\n\n" + t + "\n")

def physics():
    p = rows("divergence_check.csv")
    if not p: return "Not run yet: `python tools/divergence_check.py --data data/airfrans_test_g64.npz --checkpoints \"results/bench_full_b16_e100_s*.pt\"`.\n"
    t = "| Source | Mean abs(cell × divergence) | Relative divergence |\n|---|---|---|\n"
    t += "\n".join(f"| {r['source']} | {float(r['mean_abs_cell_divergence']):.5f} | {float(r['relative_divergence']):.3f} |" for r in p)
    return ("Incompressible flow has zero velocity divergence. Relative divergence = mean |du/dx + dv/dy| divided by mean (|du/dx| + |dv/dy|) over "
            "fluid cells away from the body: 0 means the two velocity gradients cancel perfectly, 1 means they are as unbalanced as a pure source or sink. "
            "The first row is the grid-interpolated ground truth itself, which is the floor to compare against.\n\n" + t + "\n")

def lift():
    l = rows("lift_validation.csv")
    if not l: return "Not run yet: `python tools/validate_lift.py`.\n"
    t = "| Shape | Lift-curve slope (per degree) | % of thin-airfoil theory | Cl at 0° | Cl at -5° | Cl at +5° | Cl at +10° | Cl at +15° |\n|---|---|---|---|---|---|---|---|\n"
    t += "\n".join(f"| {r['shape']} | {float(r['slope_per_deg']):.3f} | {float(r['percent_of_theory']):.0f} | {float(r['cl_at_0deg']):+.2f} | {float(r['cl_m5']):+.2f} | {float(r['cl_p5']):+.2f} | {float(r['cl_p10']):+.2f} | {float(r['cl_p15']):+.2f} |" for r in l)
    return t + "\n\nThin-airfoil theory predicts a slope of 2π per radian = 0.110 per degree. Lift is integrated from the predicted pressure only (no friction drag).\n"

def main():
    txt = f"""# Neural surrogate for airfoil flow: technical report

*Generated {dt.date.today().isoformat()} by `src/make_report.py` from the files in `results/`.*

## 1. What this project is
A U-Net trained on the AirfRANS benchmark (Reynolds-averaged Navier–Stokes simulations of flow around airfoils; arXiv:2212.07564)
that predicts, on a 64×64 grid, the horizontal velocity u/U∞, vertical velocity v/U∞ and pressure coefficient Cp from the airfoil
silhouette, the angle of attack and the inlet speed. It replaces a CFD solve with a single forward pass. A Streamlit app and a
browser demo wrap the model. The model is steady: it predicts one time-averaged flow field.

## 2. Protocol
* Data: the official AirfRANS splits. Each model is trained on the training split of its task only (80 % training, 20 % validation,
  taken from the end of the training file), and evaluated **once** on the task's official test split. Test data is never used
  for training, validation or model selection. The saved checkpoint is the last epoch.
* Tasks: `full` (in-distribution), `reynolds` and `aoa` (extrapolation to unseen Reynolds numbers and angles of attack).
* Metric: relative L2 error per simulation and per channel, over fluid cells only, `||pred - target|| / ||target||`, averaged over the
  test simulations. Because u/U∞ is close to 1 almost everywhere, its relative error is small by construction; v/U∞ and Cp
  (which are near zero away from the body) are the more demanding channels.
* Loss: mean squared error on normalised outputs, over fluid cells. Optimiser: Adam, cosine learning-rate schedule.

## 3. Accuracy
{benchmark()}{deployed()}
## 4. Uncertainty: do models know when they are wrong?
### 4.1 Ensemble
{ensemble()}
### 4.2 Disagreement probe on unfamiliar shapes
{ood()}
## 5. Physical sanity checks
### 5.1 Lift
{lift()}
### 5.2 Incompressibility (zero velocity divergence)
{physics()}
## 6. Application
* Streamlit app (`appv2.py`): upload an airfoil image, get the predicted fields, an estimated lift coefficient and a lift curve,
  a live particle animation, and a NACA four-digit equation fitted to the outline. A fit-quality check refuses to show an
  equation for shapes that are not NACA four-digit airfoils.
* A separate, optional **time-dependent mode** runs a lattice-Boltzmann Navier–Stokes solver in the browser on the uploaded shape.
  It does not use the trained network and runs at a much lower Reynolds number (about 400) than the benchmark data.
* Browser demo (`docs/index.html`): the same network running in JavaScript with the trained weights embedded.

## 7. Limitations
* The model is steady and was trained on one family of airfoils at high Reynolds numbers; it has no notion of time.
* A 64×64 grid resolves thin boundary layers and surface pressure coarsely. The lift estimate integrates this coarse pressure.
* Lift here excludes friction; no drag is reported.
* Outside the training distribution (other shapes, extreme angles) the network still returns a confident-looking field. The
  uncertainty results above quantify how well disagreement flags such cases, and they are far from perfect.

## 8. Reproduce
```
python src/run_benchmark.py --tasks full reynolds aoa --seeds 0 1 2 --epochs 100 --base 16
python src/ensemble_eval.py --checkpoints results/bench_full_b16_e100_s*.pt --data data/airfrans_test_g64.npz
python tools/validate_lift.py
python tools/ood_disagreement.py
python src/make_report.py
```
"""
    (ROOT / "REPORT.md").write_text(txt, encoding="utf-8"); print("wrote", ROOT / "REPORT.md")
if __name__ == "__main__": main()
