# NACA equation: what changed

Copy `appv2.py` over your existing one and put the five files from `src/` next to `src/models.py`. No new pip packages are needed (numpy and scipy are already in requirements.txt).

## What it does now
1. **Geometric fit (unchanged, still the main answer).** Measures the silhouette's edges and fits m, p, t.
2. **Trust check (new, `src/naca_check.py`).** Redraws the fitted NACA outline and measures its mean edge distance from the image, in % of chord.
   - <= 0.35 %: "good match" (equation shown)
   - <= 0.60 %: "rough match" (equation shown, flagged)
   - above that, or code outside the 4-digit range: **no equation**, a warning, and the flow tab warns that the prediction is unreliable.
3. **Neural-network estimate (new, `src/naca_infer.py`).** A small CNN, trained on synthetic NACA silhouettes, shown as a second opinion under the code.

## Measured results (synthetic held-out images with tilt, noise and varied resolution)
| | exact NACA code | camber err | position err | thickness err |
|---|---|---|---|---|
| Geometric fit | 264 / 300 | 0.05 % | 1.0 % | 0.34 % |
| CNN | 129 / 300 | 0.22 % | 8.8 % | 0.20 % |

Trust check: real NACA airfoils <= 0.21 % edge error; rectangle, ellipse, diamond, wedge, blob, fish and mirrored airfoil all >= 0.85 %.

## Limits
- Thresholds were calibrated on synthetic images, not photographs or scans with shading and labels.
- Airfoils facing right (nose on the right) are rejected, not auto-flipped.
- The CNN is less accurate than the geometric fit, especially for camber position (its 96x40 input is coarse).
- Retraining needs `pip install jax`: `cd src && python naca_train.py 6000 270` (repeat to resume; it writes `naca_net_weights.npz` when it stops).

## Live airflow animation inside the Streamlit app (new)
Flow field tab -> "Animate predicted airflow" now has two modes (buttons at the top of the viewer):
- **Steady prediction (your .pt):** colors come from the app's own PyTorch `predict()` (your checkpoint). Particles follow that frozen field. Nothing evolves in time, because the model is steady.
- **Time-dependent (solver):** a real Navier-Stokes solver (lattice Boltzmann, D2Q9, 160x160) runs live in the browser on your uploaded silhouette, starting from a uniform flow. You see the starting vortex, separation and vortex shedding; views: speed or vorticity; Restart button. This mode does **not** use the .pt model.

Solver checks I ran (Node, same code as the page): stable on NACA 2412/0012/6420/0006 at -10 to +20 deg; ~1.3 ms per step; attached steady wake at low angles and strong wake oscillation (stall/shedding) at 15-20 deg; circular cylinder at Re_D = 100 gives Strouhal number 0.189 (literature ~0.165 unbounded), so right in character, about 15 % high on this coarse grid.

Limits: the solver runs at Re of about 400 (a laminar/transitional regime), far below the Reynolds numbers of the AirfRANS data the .pt model was trained on, so the two modes show different physics regimes. It is 2D and meant for visualization, not engineering numbers. Inlet speed in m/s does not change the solver (only the angle of attack does).

Install: replace `appv2.py` and `src/live_flow.py`. `live_flow_preview.html` is a sample (NACA 2412, 15 deg) you can double-click to try both modes without Streamlit. The old GIF export is still under "Export airflow GIF".

## Lift coefficient and lift curve (new)
- `src/aero.py` integrates the model's predicted Cp over every body/fluid face (pressure forces only, no friction drag).
- Flow field tab: new metric **Lift coefficient (est.)**, and an expander **Lift curve: Cl versus angle of attack** (sweeps -5 to 15 degrees with the loaded checkpoint, compares with the thin-airfoil slope of 2*pi per radian = 0.110 per degree).
- Checked with the e300 checkpoint on five NACA shapes: lift-curve slope 83-91 % of thin-airfoil theory; symmetric airfoils give Cl = 0 at 0 degrees; Cl(+5) = -Cl(-5) to three digits; more camber gives more lift (0012 < 2412 < 4412). Treat it as an estimate, not a wind-tunnel number.
- The same readout is on the web page (`docs/index.html`).

## Put the web page online with GitHub Pages
`docs/index.html` is the live page (your weights are inside it, about 5 MB). Commit it, then on GitHub: **Settings -> Pages -> Build and deployment -> Source: Deploy from a branch -> Branch: main, folder: /docs -> Save**. After a minute the page is at `https://adelalmuhtaseb.github.io/NavierStokesFlowPredictor/`.

## Benchmark, uncertainty and technical report (new)
Run from the project folder (Windows CMD; use `python` if `py` is not found). The AirfRANS data must be downloaded first.
```
py src\download.py
py src\run_benchmark.py --tasks full reynolds aoa --seeds 0 1 2 --epochs 100 --base 16
py src\ensemble_eval.py --checkpoints "results\bench_full_b16_e100_s*.pt" --data data\airfrans_test_g64.npz
py tools\validate_lift.py
py tools\ood_disagreement.py
py src\make_report.py
```
* `run_benchmark.py` trains on each task's training split only and evaluates once on its official test split (`full`, plus the extrapolation tasks `reynolds` and `aoa`). It is resumable: re-run the same command and finished runs are skipped. Add `--dry-run` to print the commands without running them. Try `--tasks full --seeds 0` first to see how long one run takes.
* `src/convert_airfrans.py` now accepts `--task` (default `full`, so the old behaviour and file names are unchanged).
* `ensemble_eval.py` measures the ensemble's accuracy and whether its spread predicts its error and flags non-airfoil shapes.
* `make_report.py` writes `REPORT.md` from the files in `results/`. Sections whose results do not exist yet say how to produce them, so the report never contains placeholder numbers.
* Tested here with the repo's real `train.py` and `evaluate_airfrans_test.py` on synthetic data (plumbing only). The AirfRANS download and conversion could not be run here (no access to the dataset).
