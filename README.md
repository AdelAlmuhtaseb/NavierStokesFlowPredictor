# Navier–Stokes Flow Predictor

[![tests](https://github.com/AdelAlmuhtaseb/NavierStokesFlowPredictor/actions/workflows/tests.yml/badge.svg)](https://github.com/AdelAlmuhtaseb/NavierStokesFlowPredictor/actions/workflows/tests.yml)

A research prototype for predicting **two-dimensional airflow around an airfoil** with a neural-network surrogate trained on the [AirfRANS](https://airfrans.readthedocs.io/) dataset (Reynolds-averaged Navier–Stokes simulations; [arXiv:2212.07564](https://arxiv.org/abs/2212.07564)).

**Live browser demo:** <https://adelalmuhtaseb.github.io/NavierStokesFlowPredictor/> runs an earlier 64 × 64 model in your browser (no server). Pick a NACA shape or upload an airfoil silhouette, move the angle of attack, and the predicted flow, lift estimate and particle animation update.

The project also includes **AeroLab Flow Studio**, a Streamlit application that accepts an airfoil silhouette and an operating point, then displays predicted velocity and pressure fields, an estimated lift coefficient and a NACA four-digit fit of the uploaded outline.

> **Scientific scope:** the U-Net predicts fields learned from precomputed CFD examples. It does not run a Navier–Stokes solver for each upload, and its main particle animation visualizes the predicted *steady* velocity field. The app also has a separate, optional **time-dependent mode** that runs a small lattice-Boltzmann solver in the browser on your shape. That mode does **not** use the trained network, runs at a much lower Reynolds number (about 400) than the benchmark data, and is meant for visualization, not engineering numbers.

## Results at a glance

### Current model: 128 × 128 U-Net

Base width 16 (0.48 M parameters), 300 epochs, trained on 640 simulations of the official `full` training split. Results are on the 200-simulation official test split, mean ± standard deviation over three seeds. Lift is compared with the pressure part of the CFD lift coefficient.

| | Lift coefficient, mean absolute error | Rank correlation |
|---|---|---|
| Earlier app model (64 × 64, base 32, 300 epochs, one run) | 0.081 | 0.992 |
| **Current model, surface pressure extrapolated** | **0.037 ± 0.002** | 0.995 |
| Current model, without extrapolation | 0.046 ± 0.003 | 0.997 |

Field errors (relative L2) are 1.11% for u/U∞, 8.22% for v/U∞ and 11.11% for Cp, with a three-channel average of 6.81 ± 0.10%. **Do not compare field errors across grid sizes:** the 64 × 64 and 128 × 128 errors are measured at different points. Lift can be compared, because both are checked against the same CFD values. The two models differ in grid, width and lift method, so this comparison does not isolate any one change. The app averages the three models; the figures above are for single models.

**Against baselines with no learning** (same 200 test cases, same scoring; `tools/baselines.py`):

| Method | Lift error | u/U∞ | v/U∞ | Cp | Field average |
|---|---|---|---|---|---|
| Mean training field | 0.494 | 6.20% | 98.31% | 83.78% | 62.76% |
| Most similar training case | 0.114 | 3.53% | 22.14% | 23.45% | 16.37% |
| **Current model** | **0.037** | **1.11%** | **8.22%** | **11.11%** | **6.81%** |

The model's lift error is about a third of that from copying the most similar training case (matched on angle, speed and shape), and its field error is less than half. A different similarity rule could give a stronger or weaker baseline.

**What made the difference** (lift error on the 160 validation simulations, three seeds, base width 16):

| Grid | Epochs | Lift method | Lift error |
|---|---|---|---|
| 64 | 100 | first fluid cell | 0.081 ± 0.005 |
| 128 | 100 | first fluid cell | 0.057 ± 0.004 |
| 128 | 300 | first fluid cell | 0.040 ± 0.003 |
| 128 | 300 | extrapolated to the surface | 0.032 ± 0.004 |

* Even with the true CFD fields, the grid and lift method give an error of 0.073 at 64 × 64 and 0.030 at 128 × 128 (first fluid cell). Most of the original lift error came from this, not from the network.
* Extrapolating the pressure (weight 0.5) was chosen on the validation data. It did not help the less accurate 100-epoch models consistently.
* An extra signed-distance input, estimated from the body mask, gave no clear improvement (0.060 ± 0.012 against 0.057 ± 0.004, 128 × 128, 100 epochs).
* These results cover unseen simulations within the training conditions. The 128 × 128 model has **not** been tested on the `reynolds` or `aoa` extrapolation tasks.

### Earlier 64 × 64 experiments

The results from here to the end of this section were measured with the 64 × 64 models.

All errors are relative L2 errors on the **official, untouched 200-simulation AirfRANS test split** (the `full` task), averaged over simulations and over the three outputs.

| Model | Mean relative L2 | u/U∞ | v/U∞ | Cp |
|---|---|---|---|---|
| **App model**: U-Net, base width 32, 300 epochs, 1.93 M parameters | **5.02%** | 1.01% | 6.53% | 7.52% |
| Benchmark: U-Net, base width 16, 100 epochs, 0.48 M parameters (mean ± std over 3 seeds) | 7.68 ± 0.29% | 1.31 ± 0.08% | 10.32 ± 0.39% | 11.41 ± 0.44% |
| Ensemble of the three benchmark seeds | 6.68% | | | |

* Prediction takes about 5–9 ms per airfoil on a laptop CPU (whole test batch divided by the number of samples; varies from run to run).
* **Training data was verified, not assumed.** `tools/verify_training_split.py` recomputes the normalisation statistics stored in a checkpoint and shows that the app model was trained on exactly the first 640 simulations of the official training split, so it never saw a test simulation. (How the 300-epoch, base-32 configuration was chosen is not documented, so the three-seed benchmark, which follows the protocol below exactly, is the cleaner estimate of generalisation.)
* Relative L2 error is an **error metric**, not an accuracy percentage. u/U∞ is close to 1 almost everywhere, so its relative error is small by construction; v/U∞ and Cp are the more demanding channels.

**Extrapolation to unseen conditions.** AirfRANS defines two harder tasks: `reynolds` (test simulations at Reynolds numbers outside the training range) and `aoa` (test simulations at angles of attack outside the training range). Same protocol and the same base-16 U-Net, three seeds each, evaluated once on each task's official test split:

| Task | Official split (train / test) | Mean relative L2 | u/U∞ | v/U∞ | Cp |
|---|---|---|---|---|---|
| `full` (in-distribution) | 800 / 200 | 7.68 ± 0.29% | 1.31 ± 0.08% | 10.32 ± 0.39% | 11.41 ± 0.44% |
| `reynolds` (unseen Reynolds numbers) | 504 / 496 | 10.17 ± 0.25% | 1.58 ± 0.08% | 14.13 ± 0.58% | 14.80 ± 0.36% |
| `aoa` (unseen angles of attack) | 804 / 196 | 14.20 ± 0.52% | 2.13 ± 0.06% | 16.15 ± 0.68% | 24.33 ± 0.96% |

(Eighty percent of each training split is used for training and twenty percent for validation.) The error grows when the model leaves its training conditions. On unseen angles of attack, where the training set is about the same size as in the in-distribution task, the mean error is 1.85 times larger and the pressure error reaches 24%. On unseen Reynolds numbers the error is 2.5 points larger, but that task also has fewer training simulations (504), so the effect of extrapolation and of less data are mixed together. The app model was not evaluated on these tasks: the three tasks split the same 1,000 simulations differently, so a model trained on the `full` training split would likely have seen some of their test simulations.

**Does a physics constraint help?** Real incompressible flow has zero velocity divergence, and the AirfRANS data on this grid is nearly divergence-free (relative divergence about 0.05, where 0 is perfect and 1 is as unbalanced as a pure source or sink). The trained networks are less physical: 0.26 to 0.29 in-distribution and 0.32 to 0.37 on the extrapolation tasks. I added an optional training penalty on the discrete divergence of the predicted velocity (`--div-weight`, `src/physics.py`) and tested weight 1:

| Task | Relative divergence, no penalty → penalty | Mean relative L2 error, no penalty → penalty |
|---|---|---|
| `full`, 3 seeds | 0.27 → 0.19 | 7.68 ± 0.29% → 7.53 ± 0.54% |
| `reynolds`, 1 seed | 0.32 → 0.24 | 9.90% → 9.90% |
| `aoa`, 1 seed | 0.37 → 0.29 | 14.79% → 14.96% |

The penalty makes the predictions about 25–30% more divergence-free, consistently across all three tasks and all three seeds of the `full` task, but at this weight it made no measurable difference to accuracy: every error difference is within seed-to-seed noise. Before running the experiment I decided that a drop of more than about 0.6 points in mean error (two seed standard deviations) would count as an improvement; it was not reached. Weight 1 was used for the comparisons above. A single run at weight 10 (`full`, seed 0) gave 7.56% against 8.01% without the penalty, which is too little to draw a conclusion. The extrapolation comparisons use a single seed.

**Does the model know when it is wrong?** In the three-model ensemble the spread between members tracks the true error (Spearman correlation 0.89 over the test set): the error was 3.0% in the most confident fifth of test cases and 12.6% in the least confident fifth. Using the spread to flag shapes the model was not trained on works only moderately (AUROC between 0.67 and 0.95 depending on the shape).

**Physical sanity check (64 × 64 app model).** Integrating the predicted pressure around the body gives a lift coefficient. Across five NACA shapes the lift-curve slope is 83–91% of thin-airfoil theory (0.110 per degree), symmetric airfoils give zero lift at 0°, and more camber gives more lift. This counts pressure forces only (no friction drag).

![Lift curves from the trained U-Net](docs/lift_curve.png)

**Where the model is weakest.** Error depends strongly on the angle of attack. In an earlier independent-protocol run of a base-16 U-Net (7.76% mean error on the 200 test simulations), the three-channel error was 12.4% for angles between −5° and 0° and 4.3% between 10° and 15° (Spearman correlation −0.81 between angle and error). Part of this trend may come from the relative metric itself, which divides by the size of the target field and so inflates the error when the flow is nearly symmetric; I have not separated the two effects.

![Test error versus angle of attack](results/error_vs_angle_of_attack.png)

See the [model card](MODEL_CARD.md) for intended use and known limitations.

The full write-up, generated from the files in `results/`, is in [REPORT.md](REPORT.md).

## Features

### AeroLab Flow Studio (`appv2.py`)

- Upload a side-on airfoil silhouette (PNG, JPG, JPEG or BMP).
- Set the angle of attack (−10° to 20°) and inlet speed (10–100 m/s), with a warning outside the training range (about −5° to 15° and 31–94 m/s).
- Automatically refresh the prediction when the image or operating point changes.
- View predicted flow speed, pressure coefficient, horizontal velocity and vertical velocity, with streamlines derived from the predicted velocity field.
- See an **estimated lift coefficient** for the shape, and compute a **lift curve** (Cl versus angle of attack) next to the thin-airfoil slope.
- Run an **angle sweep**: particles move through the steady predictions from −5° to 15°, with the lift curve.
- See how much the three models disagree about lift.
- Inspect the 128 × 128 body-mask grid supplied to the model.
- Watch a **live particle animation** with two modes: the *steady prediction* from the trained network, or the optional *time-dependent solver* described above, where vortices form and shed.
- View the image-based NACA fit, its geometric error measures and the corresponding equations.

### Airfoil geometry estimation

The Shape and equations tab fits a standard NACA four-digit profile to the uploaded silhouette and reports:

- **m:** maximum camber as a fraction of chord;
- **p:** chordwise location of maximum camber;
- **t:** maximum thickness as a fraction of chord;
- the nearest NACA four-digit designation when the fitted values map to one; and
- camber-line and half-thickness fitting RMSE values.

This is a **geometric best-fit calculation performed separately from the U-Net**. A small CNN trained on synthetic NACA silhouettes (`src/naca_train.py`) gives an independent second estimate; it is less accurate than the geometric fit (see `docs/NACA_NOTES.md`).

**Trust check.** An arbitrary image always has a "closest" NACA shape, so the app measures how far the fitted outline is from the uploaded one (mean edge distance in % of chord). It shows the equation only for a good or rough match and refuses it for shapes that are not NACA four-digit airfoils. On synthetic test images, noisy and tilted NACA airfoils scored 0.21% or better, while rectangles, ellipses, diamonds, wedges, blobs and mirrored airfoils scored 0.85% or worse. The thresholds have not been calibrated on real photographs or scans.

## How the flow model works

The AirfRANS point-cloud data is interpolated onto a regular **128 × 128** grid over:

- x/c from −0.5 to 1.5;
- y/c from −1.0 to 1.0.

The U-Net receives four input channels:

1. airfoil/body mask;
2. cos(α), where α is the angle of attack;
3. sin(α); and
4. inlet speed normalized by 100 m/s.

It predicts three fields:

- **u/U∞:** normalized horizontal velocity;
- **v/U∞:** normalized vertical velocity; and
- **Cp:** pressure coefficient, using the AirfRANS pressure target normalized by the dynamic-pressure scale.

The displayed flow-speed magnitude is derived from the two predicted velocity components:

**speed / U∞ = √[(u / U∞)² + (v / U∞)²]**

The application loads `results/unet_g128_e300_s0.pt`, `s1` and `s2` and averages their predictions. A checkpoint uploaded in the sidebar must have been trained on the 128 × 128 grid.

## Quick start

### 1. Get the project and install dependencies

```bash
git clone https://github.com/AdelAlmuhtaseb/NavierStokesFlowPredictor.git
cd NavierStokesFlowPredictor
python -m pip install -r requirements.txt
```

On Windows you can use `py` instead of `python`.

### 2. Run AeroLab

```bash
python -m streamlit run appv2.py
```

Streamlit prints a local address (normally http://localhost:8501) to open in your browser.

### 3. Upload an airfoil

For best results, use a **filled, high-contrast airfoil silhouette** on a plain background. The airfoil should be viewed side-on, with its chord horizontal. Crop away labels, axes and other marks. A clean silhouette helps the image-processing step identify the body mask.

The app uses whichever of the three 128 × 128 checkpoints are in `results/`. When none is available, add a compatible `.pt` checkpoint using the uploader in the sidebar.

## Training and evaluation

The repository includes scripts for downloading AirfRANS, converting its official splits, training a U-Net or FNO model, and evaluating a saved U-Net checkpoint.

### Reproduce the current 128 × 128 results

```bash
python src/download.py
python src/convert_airfrans.py --root data/Dataset --out-dir data --grid 128
python src/train.py --data data/airfrans_train_g128.npz --epochs 300 --batch 32 --lr 0.001 --sched cosine --base 16 --seed 0 --name unet_g128_e300_s0
```

Repeat the last command with seeds 1 and 2. `tools/final_test.py` also needs the 64 × 64 test file (`--grid 64`):

```bash
python tools/final_test.py
python src/evaluate_airfrans_test.py --data data/airfrans_test_g128.npz --checkpoint results/unet_g128_e300_s0.pt --out results/test_fields_g128_s0.csv
```

The commands below reproduce the earlier 64 × 64 experiments.

### 1. Download AirfRANS

```bash
python src/download.py
```

### 2. Convert the official splits separately

```bash
python src/convert_airfrans.py --root data/Dataset --out-dir data --grid 64
```

This creates:

- `data/airfrans_train_g64.npz` — the official 800-simulation training split;
- `data/airfrans_test_g64.npz` — the official 200-simulation test split.

The converter keeps these files separate by default. Do not combine the official splits when reporting an independent test result. Add `--task reynolds` or `--task aoa` to convert the extrapolation tasks (the files are then named `airfrans_<task>_train_g64.npz` and `airfrans_<task>_test_g64.npz`).

### 3. Train using only the official training split

```bash
python src/train.py --model unet --data data/airfrans_train_g64.npz --epochs 100 --batch 32 --lr 0.001 --sched cosine --base 16 --name unet_airfrans_g64_independent
```

The training script uses 80% of the supplied training file for training and the remaining 20% for validation. With the full 800-case training split, that is 640 training cases and 160 validation cases. The official test file is not needed during training or model selection.

To train the optional Fourier Neural Operator baseline, use `--model fno`. The Streamlit app currently loads the U-Net checkpoint format.

### 4. Evaluate once on the untouched official test split

```bash
python src/evaluate_airfrans_test.py --data data/airfrans_test_g64.npz --checkpoint results/unet_airfrans_g64_independent.pt
```

The evaluator reports per-simulation relative L2 errors over fluid cells for u/U∞, v/U∞ and Cp. It prints the mean, median and 90th percentile for each channel, a three-channel macro-average, and batch-average inference time per sample. It also writes:

```
results/airfrans_independent_test.csv
```

Use these metrics with the exact checkpoint and test protocol that produced them. An earlier 7.14% figure came from a workflow that used the official test cases for validation during training; it is a validation result, not an independent test result, and the numbers above replace it.

### 5. Reproduce the benchmark, ensemble and report in a few commands

```bash
python src/run_benchmark.py --tasks full --seeds 0 1 2 --epochs 100 --base 16
python src/ensemble_eval.py --checkpoints "results/bench_full_b16_e100_s*.pt" --data data/airfrans_test_g64.npz
python tools/validate_lift.py
python tools/ood_disagreement.py
python tools/verify_training_split.py
python src/make_report.py
```

Extrapolation tasks and the physics penalty (the first run of each extrapolation task also converts its data, which takes a few hours):

```bash
python src/run_benchmark.py --tasks reynolds aoa --seeds 0 1 2 --epochs 100 --base 16
python src/run_benchmark.py --tasks full reynolds aoa --seeds 0 --epochs 100 --base 16 --div-weight 1
python tools/divergence_check.py --data data/airfrans_test_g64.npz --checkpoints "results/bench_full_b16_e100_s*.pt" "results/bench_full_b16_e100_div1_s*.pt"
```

`run_benchmark.py` is resumable: finished runs are skipped. `make_report.py` writes `REPORT.md` from the result files only, so no number in the report is typed by hand.

## Limitations and responsible interpretation

- The model predicts **2D** fields on a fixed 128 × 128 grid, which does not resolve the boundary layer; it does not model a full three-dimensional flow.
- **Accuracy drops outside the training conditions** (measured with the 64 × 64 models): on unseen angles of attack the mean error was about 1.85 times the in-distribution error, and the pressure error reached 24%.
- The 64 × 64 models' velocity fields were less divergence-free than the data; the 128 × 128 models have not been checked.
- Predictions are learned from the coverage and assumptions of the AirfRANS training data. Results for geometries or operating conditions outside that coverage may be unreliable, and the network still returns a confident-looking field for them.
- The lift coefficient is an estimate from the predicted pressure on a coarse grid (pressure forces only). The app does not calculate drag, stall angle, or structural stability.
- The network is steady: it has no notion of time. The steady particle animation visualizes paths through one predicted velocity field. The optional time-dependent mode shows vortex shedding, but it comes from a separate low-Reynolds-number solver, not from the network.
- NACA parameters are estimated from the uploaded image and depend on image quality, orientation, scale and how closely the geometry resembles a NACA four-digit profile.
- Inference time depends on the device and software environment; compare timings only under clearly stated conditions.

## Main files

| Path | Purpose |
|---|---|
| `appv2.py` | AeroLab Streamlit application |
| `docs/index.html` | Browser demo (the trained network in JavaScript; served by GitHub Pages) |
| `src/models.py` | U-Net and Fourier Neural Operator definitions |
| `src/download.py` | AirfRANS dataset download |
| `src/convert_airfrans.py` | Conversion of official AirfRANS splits to regular grids (`--task` selects the benchmark task) |
| `src/train.py` | Model training and validation |
| `src/evaluate_airfrans_test.py` | Independent evaluation on the official test split |
| `src/run_benchmark.py` | Resumable benchmark over tasks and seeds |
| `src/ensemble_eval.py` | Ensemble accuracy and uncertainty |
| `src/sweep_flow.py` | Angle-of-attack sweep animation |
| `tools/lift_vs_cfd.py`, `tools/lift_surface.py`, `tools/final_test.py` | Lift error against CFD: validation checks and test evaluation |
| `src/aero.py` | Lift coefficient from the predicted pressure |
| `src/physics.py` | Discrete divergence diagnostics and the optional incompressibility training penalty |
| `src/live_flow.py` | Live particle animation and the optional time-dependent solver |
| `src/naca_check.py`, `src/naca_infer.py`, `src/naca_data.py`, `src/naca_train.py` | NACA fit quality check and the small learned NACA estimator |
| `src/make_report.py` | Generates `REPORT.md` from `results/` |
| `tools/` | Reproducible checks: lift validation, disagreement probe, training-split verification, divergence check |
| `tests/`, `.github/workflows/tests.yml` | Automated tests (run on every push) |
| `MODEL_CARD.md` | Intended use, data, metrics and limitations of the model |
| `docs/NACA_NOTES.md` | Measurements for the NACA fit, shape check and learned NACA estimator |
| `results/` | Model checkpoints, experiment logs and evaluation output |

## Dataset

The flow surrogate is trained using [AirfRANS](https://airfrans.readthedocs.io/), a benchmark of aerodynamic flows around airfoils. Please refer to the dataset documentation and its associated publication for dataset details and usage conditions.
