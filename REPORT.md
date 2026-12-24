# Neural surrogate for airfoil flow: technical report

*Generated 2026-12-24 by `src/make_report.py` from the files in `results/`.*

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
| Task | Seeds | Test sims | Relative L2, mean of u, v, Cp (%) | u (%) | v (%) | Cp (%) | Inference (ms/sample, batched) |
|---|---|---|---|---|---|---|---|
| full | 3 | 200 | 7.68 ± 0.29 | 1.31 ± 0.08 | 10.32 ± 0.39 | 11.41 ± 0.44 | 7.256 ± 1.987 |
| full, divergence penalty 1 | 3 | 200 | 7.53 ± 0.54 | 1.35 ± 0.06 | 9.71 ± 0.59 | 11.51 ± 1.01 | 4.478 ± 0.958 |
| full, divergence penalty 10 | 1 | 200 | 7.56 (single run) | 1.47 (single run) | 9.65 (single run) | 11.56 (single run) | 4.908 (single run) |
| reynolds | 3 | 496 | 10.17 ± 0.25 | 1.58 ± 0.08 | 14.13 ± 0.58 | 14.80 ± 0.36 | 4.998 ± 0.343 |
| aoa | 3 | 196 | 14.20 ± 0.52 | 2.13 ± 0.06 | 16.15 ± 0.68 | 24.33 ± 0.96 | 5.029 ± 0.647 |
| reynolds, divergence penalty 1 | 1 | 496 | 9.90 (single run) | 1.73 (single run) | 12.80 (single run) | 15.16 (single run) | 5.020 (single run) |
| aoa, divergence penalty 1 | 1 | 196 | 14.95 (single run) | 2.26 (single run) | 17.56 (single run) | 25.04 (single run) | 5.554 (single run) |

Mean ± standard deviation over seeds. U-Net configurations: base width 16 / 100 epochs. Each model is trained on its task's training split only.

### Model used by the app
`unet_airfrans_g64_b32_e300.pt` (a wider U-Net, base width 32, trained for longer; 300 epochs per its file name), evaluated once on the same 200 official test simulations: mean relative L2 error **5.02%** (u 1.01%, v 6.53%, Cp 7.52%). It differs from the benchmark models above in size and training length, so the two are not a like-for-like comparison.

Training provenance (verified): the checkpoint's normalisation statistics equal those of the first 640 simulations of the official training split, so it was trained on those only and never saw a test simulation (`tools/verify_training_split.py`).

## 4. Uncertainty: do models know when they are wrong?
### 4.1 Ensemble
3 members, 200 test simulations.

| Quantity | Value |
|---|---|
| Mean relative L2, single member (%) | 7.68 |
| Mean relative L2, ensemble mean (%) | 6.68 |
| Spearman correlation, ensemble spread vs error | 0.89 |
| Error in the most certain fifth of cases (%) | 3.02 |
| Error in the least certain fifth of cases (%) | 12.62 |

AUROC for flagging out-of-distribution shapes by ensemble spread (0.5 = chance, 1 = perfect):

| Shape | AUROC |
|---|---|
| rectangle | 0.84 |
| ellipse | 0.75 |
| diamond | 0.78 |
| wedge | 0.67 |
| NACA 0040 (very thick) | 0.95 |
| camber 12% (above 9%) | 0.91 |

### 4.2 Disagreement probe on unfamiliar shapes
Disagreement between 2 checkpoints (std across models over fluid cells, relative to the predicted field's spread), on ordinary NACA four-digit airfoils versus shapes the network was not trained on.

| Shape group | Samples | Median disagreement | 90th percentile | AUROC vs typical airfoils |
|---|---|---|---|---|
| NACA airfoils (typical) | 60 | 0.026 | 0.064 | n/a |
| rectangle | 30 | 0.068 | 0.095 | 0.87 |
| ellipse | 30 | 0.051 | 0.075 | 0.74 |
| diamond | 30 | 0.068 | 0.075 | 0.85 |
| wedge | 30 | 0.037 | 0.059 | 0.68 |
| NACA 0040 (very thick) | 30 | 0.069 | 0.090 | 0.87 |
| camber 12% (above 9%) | 30 | 0.086 | 0.213 | 0.95 |

## 5. Physical sanity checks
### 5.1 Lift
| Shape | Lift-curve slope (per degree) | % of thin-airfoil theory | Cl at 0° | Cl at -5° | Cl at +5° | Cl at +10° | Cl at +15° |
|---|---|---|---|---|---|---|---|
| NACA 0012 | 0.091 | 83 | -0.00 | -0.45 | +0.45 | +0.89 | +1.23 |
| NACA 2412 | 0.100 | 91 | +0.19 | -0.32 | +0.70 | +1.14 | +1.46 |
| NACA 4412 | 0.097 | 88 | +0.43 | -0.07 | +0.92 | +1.35 | +1.65 |
| NACA 0009 | 0.091 | 83 | -0.00 | -0.45 | +0.45 | +0.90 | +1.19 |
| NACA 0021 | 0.095 | 87 | -0.01 | -0.47 | +0.47 | +0.92 | +1.31 |

Thin-airfoil theory predicts a slope of 2π per radian = 0.110 per degree. Lift is integrated from the predicted pressure only (no friction drag).

### 5.2 Incompressibility (zero velocity divergence)
Incompressible flow has zero velocity divergence. Relative divergence = mean |du/dx + dv/dy| divided by mean (|du/dx| + |dv/dy|) over fluid cells away from the body: 0 means the two velocity gradients cancel perfectly, 1 means they are as unbalanced as a pure source or sink. The first row is the grid-interpolated ground truth itself, which is the floor to compare against.

| Source | Mean abs(cell × divergence) | Relative divergence |
|---|---|---|
| ground truth (grid-interpolated data) | 0.00041 | 0.049 |
| bench_reynolds_b16_e100_div1_s0.pt | 0.00210 | 0.243 |
| bench_reynolds_b16_e100_s0.pt | 0.00297 | 0.322 |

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
