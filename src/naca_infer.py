"""Predict NACA 4-digit parameters from a filled airfoil silhouette (numpy only).
predict_naca(component) -> dict(m, p, t, code)"""
import numpy as np
from pathlib import Path
from scipy import ndimage
try:
    from .naca_data import H, W, X, Yo, render
except ImportError:
    from naca_data import H, W, X, Yo, render
_P = None
def _weights():
    global _P
    if _P is None: _P = dict(np.load(Path(__file__).with_name('naca_net_weights.npz')))
    return _P
def _conv(x, w, b):                         # x (H,W,Ci)  w (3,3,Ci,Co)
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0))); h, wd, _ = x.shape
    out = np.zeros((h, wd, w.shape[3]), np.float32)
    for dy in range(3):
        for dx in range(3): out += xp[dy:dy+h, dx:dx+wd] @ w[dy, dx]
    return np.maximum(out + b, 0)
def _pool(x): h, w, c = x.shape; return x.reshape(h//2, 2, w//2, 2, c).max((1, 3))
def net(mask):
    P = _weights(); x = mask[..., None].astype(np.float32)
    for i in range(4):
        x = _conv(x, P[f'c{i}w'], P[f'c{i}b'])
        if i < 3: x = _pool(x)
    o = np.maximum(x.reshape(-1) @ P['d0w'] + P['d0b'], 0) @ P['d1w'] + P['d1b']
    return float(o[0]*.07), float(o[1]*.25 + .45), float(o[2]*.1 + .15)
def frame(component):
    """Crop to the bounding box exactly like the app does: chord = width, centred vertically."""
    rows, cols = np.where(component > 0); x0, x1 = cols.min(), cols.max(); chord = float(x1 - x0)
    ymid = (rows.min() + rows.max()) / 2
    px = x0 + X * chord; py = ymid - Yo * chord
    xx, yy = np.meshgrid(px, py)
    return ndimage.map_coordinates(component.astype(np.float32), [yy, xx], order=0, cval=0) > .5
def predict_naca(component):
    """Learned estimate of (m, p, t) from a filled silhouette. Returns a dict with a rounded NACA code."""
    m, p, t = net(frame(component))
    m = 0.0 if m < .0035 else min(max(m, 0), .09); p = min(max(p, .15), .75); t = min(max(t, .03), .30)
    code = f"NACA {int(round(m*100))}{0 if m == 0 else int(round(p*10))}{int(round(t*100)):02d}"
    return dict(m=m, p=p, t=t, code=code)
