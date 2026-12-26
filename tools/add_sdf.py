"""Add a signed distance channel to a dataset file (positive outside the airfoil, negative inside).

The distance is computed from the body mask (input channel 0), so it is accurate to about one grid cell.
The new channel goes LAST, so channel 0 is still the mask and train.py needs no changes.

Put this file in tools/ and run it from the repository root:
  py tools/add_sdf.py data/airfrans_train_g128.npz
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

src = Path(sys.argv[1])
out = src.with_name(f"{src.stem}_sdf.npz")

d = np.load(src)
data = {key: d[key] for key in d.files}
imgs = data["imgs"]
cell = 2.0 / (imgs.shape[-1] - 1)  # grid spacing in chord lengths

sdf = np.empty((len(imgs), 1, *imgs.shape[-2:]), dtype=imgs.dtype)
for i, mask in enumerate(imgs[:, 0] > 0.5):
    sdf[i, 0] = (distance_transform_edt(~mask) - distance_transform_edt(mask)) * cell

data["imgs"] = np.concatenate([imgs, sdf], axis=1)
np.savez(out, **data)
print(f"saved {out}: input shape {data['imgs'].shape}, distance from {sdf.min():.3f} to {sdf.max():.3f} chords")
