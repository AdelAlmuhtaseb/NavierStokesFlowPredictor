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
