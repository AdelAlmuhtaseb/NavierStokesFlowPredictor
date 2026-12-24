# Model card: U-Net airfoil flow surrogate

## Summary
A convolutional U-Net that predicts the steady, time-averaged flow around a 2D airfoil on a 64 × 64 grid: horizontal velocity u/U∞, vertical velocity v/U∞ and pressure coefficient Cp. It stands in for a Reynolds-averaged Navier–Stokes (RANS) solve. It has no notion of time.

## Model details
| | |
|---|---|
| Checkpoint used by the app | `results/unet_airfrans_g64_b32_e300.pt` |
| Architecture | U-Net: convolutions with ReLU, max-pooling, transposed convolutions, no batch normalisation |
| Width / parameters | base width 32, 1,925,955 parameters |
| Inputs (4 channels) | body mask, cos α, sin α, inlet speed / 100 m/s |
| Outputs (3 channels) | u/U∞, v/U∞, Cp (normalised with statistics from the training set) |
| Training | Adam, learning rate 1e-3 with cosine schedule, 300 epochs, loss = mean squared error on normalised outputs over fluid cells |
| Benchmark models | the same architecture at base width 16 (482,211 parameters), 100 epochs, seeds 0, 1 and 2 |

## Intended use
Teaching, demonstrations, and fast exploration of how pressure and velocity fields change with angle of attack and airfoil shape. **Not** for design sign-off, certification, or any safety-critical decision.

## Training and evaluation data
* [AirfRANS](https://airfrans.readthedocs.io/) (arXiv:2212.07564), official `full` task: 800 training and 200 test simulations.
* The app checkpoint was trained on the first 640 simulations of the official training split. This was verified from the checkpoint's normalisation statistics (`tools/verify_training_split.py`). Test simulations were never used for training.
* All reported errors are on the official 200-simulation test split.

## Performance (official test split, relative L2 error over fluid cells)
| Model | Mean of 3 channels | u/U∞ | v/U∞ | Cp |
|---|---|---|---|---|
| App checkpoint (base 32, 300 epochs) | 5.02% | 1.01% | 6.53% | 7.52% |
| Benchmark, base 16, mean ± std over 3 seeds | 7.68 ± 0.29% | 1.31 ± 0.08% | 10.32 ± 0.39% | 11.41 ± 0.44% |
| Three-model ensemble of the benchmark seeds | 6.68% | | | |

Inference takes about 5–9 ms per airfoil on a laptop CPU (batched; varies by run).
The ensemble's spread tracks its error (Spearman 0.89): 3.0% error in the most confident fifth of cases versus 12.6% in the least confident fifth.

## Known limitations
* **Error depends strongly on angle of attack.** In an earlier independent-protocol base-16 run, the three-channel error was 12.4% between −5° and 0° and 4.3% between 10° and 15° (`results/diagnostic_report.txt`). Part of this may come from the relative metric itself, which divides by a small number when the flow is nearly symmetric; this has not been separated out.
* **Accuracy drops outside the training conditions.** For the base-16 benchmark models (three seeds each, official test splits), the mean relative L2 error was 7.68 ± 0.29% in-distribution, 10.17 ± 0.25% on unseen Reynolds numbers and 14.20 ± 0.52% on unseen angles of attack (pressure error 24.33 ± 0.96%). The app model was not evaluated on these tasks, because its training split overlaps their test sets.
* **Predictions are less divergence-free than the data.** Relative velocity divergence is 0.17 for the app model and 0.26–0.29 for the base-16 models, against 0.05 for the ground truth on this grid. An optional training penalty (`--div-weight`) reduces it by about 25–30% without a measurable change in accuracy at weight 1.
* **Out-of-distribution inputs still produce confident-looking fields.** Ensemble spread flags unfamiliar shapes only moderately (AUROC 0.67–0.95 depending on the shape).
* The 64 × 64 grid resolves boundary layers and surface pressure coarsely. The lift estimate integrates this coarse pressure (pressure forces only; its slope is 83–91% of thin-airfoil theory across five NACA shapes). No drag is predicted.
* 2D, steady, one family of airfoils at high Reynolds numbers.
* The optional time-dependent mode in the app is a separate lattice-Boltzmann solver at Reynolds number of about 400. It is not this model.

## How to reproduce
See the README ("Reproduce the benchmark, ensemble and report") and `REPORT.md`.
