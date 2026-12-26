# Model card: U-Net airfoil flow surrogate

## Summary
A convolutional U-Net that predicts the steady, time-averaged flow around a 2D airfoil on a 128 × 128 grid: horizontal velocity u/U∞, vertical velocity v/U∞ and pressure coefficient Cp. It stands in for a Reynolds-averaged Navier–Stokes (RANS) solve. It has no notion of time.

## Model details
| | |
|---|---|
| Checkpoints used by the app | `results/unet_g128_e300_s0.pt`, `s1`, `s2` (predictions averaged) |
| Architecture | U-Net: convolutions with ReLU, max-pooling, transposed convolutions, no batch normalisation |
| Width / parameters | base width 16, 482,211 parameters per model |
| Inputs (4 channels) | body mask, cos α, sin α, inlet speed / 100 m/s |
| Outputs (3 channels) | u/U∞, v/U∞, Cp (normalised with statistics from the training set) |
| Training | Adam, learning rate 1e-3 with cosine schedule, 300 epochs, mean squared error on normalised outputs over fluid cells, seeds 0, 1 and 2 |
| Lift | pressure integrated around the body, extrapolated to the surface (weight 0.5) |

## Intended use
Teaching, demonstrations, and fast exploration of how pressure and velocity fields change with angle of attack and airfoil shape. **Not** for design sign-off, certification, or any safety-critical decision.

## Training and evaluation data
* [AirfRANS](https://airfrans.readthedocs.io/) (arXiv:2212.07564), official `full` task: 800 training and 200 test simulations.
* Each model was trained on the first 640 simulations of the official training split. The other 160 were used for validation and for choosing the grid, training length and lift method.
* Training covers angles of attack of about −5° to 15° and inlet speeds of about 31 to 94 m/s.

## Performance (official test split, single models, mean ± std over 3 seeds)
| Measure | Value |
|---|---|
| Lift coefficient, mean absolute error against CFD pressure lift | 0.037 ± 0.002 |
| Field error (relative L2), mean of 3 channels | 6.81 ± 0.10% |
| u/U∞, v/U∞, Cp | 1.11%, 8.22%, 11.11% |

Copying the most similar training case gives a lift error of 0.114 and a field error of 16.37%. The three-model average used by the app has not been scored separately on the test set. Predicting all 200 test cases took about 20–36 ms per case on a laptop CPU.

## Known limitations
* The 128 × 128 grid does not resolve the boundary layer. With the true CFD fields, the grid and lift method still give a lift error of 0.022 on the test set.
* The 128 × 128 models have **not** been tested on unseen Reynolds numbers or angles of attack. The earlier 64 × 64 models were clearly less accurate there (see the README).
* Velocity divergence, the thin-airfoil lift-slope check and error versus angle of attack have not been measured for these models.
* Disagreement between the three models does not guarantee that a prediction is right or wrong.
* Out-of-range inputs still produce confident-looking fields.
* Pressure forces only; no drag is predicted. 2D, steady, one family of airfoils.
* The app's time-dependent mode is a separate lattice-Boltzmann solver at a Reynolds number of about 400. It is not this model.

## How to reproduce
See "Reproduce the current 128 × 128 results" in the README. `REPORT.md` covers the earlier 64 × 64 experiments.
