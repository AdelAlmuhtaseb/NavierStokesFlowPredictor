"""Synthetic NACA 4-digit silhouettes, framed like the app frames an uploaded image:
cropped to the bounding box, chord = image width, vertically centred on the body."""
import numpy as np
H, W = 40, 96                      # grid cells; cell size = chord/(W-1)
X = np.linspace(0, 1, W)           # chord positions of the columns
Yo = (np.arange(H) - (H - 1) / 2) / (W - 1)   # row offsets (chord units)

def thick(x, t):
    x = np.clip(x, 0, 1)
    return 5 * t * (.2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1015*x**4)

def camber(x, m, p):
    x = np.clip(x, 0, 1); m = np.asarray(m, float)[..., None] if np.ndim(x) > np.ndim(m) else m
    p = np.asarray(p, float)[..., None] if np.ndim(x) > np.ndim(p) else p
    ps = np.where(p > 0, p, .4)
    return np.where(x < ps, m/ps**2*(2*ps*x - x*x), m/(1-ps)**2*(1 - 2*ps + 2*ps*x - x*x))

def inside(x, y, m, p, t):
    """x,y: (B,H,W); m,p,t: (B,) -> bool (B,H,W)"""
    m, p, t = (a[:, None, None] for a in (m, p, t))
    return (x >= 0) & (x <= 1) & (np.abs(y - camber(x, m, p)) <= thick(x, t))

def vmid(m, p, t):
    xs = np.linspace(0, 1, 200)[None, :]
    yc = camber(xs, m, p); yt = thick(xs, t[:, None])
    return (np.max(yc + yt, 1) + np.min(yc - yt, 1)) / 2

def render(m, p, t, rng=None):
    B = len(m)
    x = np.broadcast_to(X[None, None, :], (B, H, W)).copy()
    y = np.broadcast_to(Yo[None, :, None], (B, H, W)).copy() + vmid(m, p, t)[:, None, None]
    if rng is not None:                                   # image imperfections
        phi = np.clip(rng.normal(0, .02, B), -.07, .07)[:, None, None]   # small tilt (rad)
        xr, yr = x - .5, y - vmid(m, p, t)[:, None, None]
        x = (np.cos(phi)*xr + np.sin(phi)*yr) / rng.normal(1, .008, (B, 1, 1)) + .5
        y = (-np.sin(phi)*xr + np.cos(phi)*yr) + vmid(m, p, t)[:, None, None]
        res = rng.uniform(70, 500, (B, 1, 1))             # source resolution (pixels per chord)
        x, y = np.round(x*res)/res, np.round(y*res)/res
    img = inside(x, y, m, p, t)
    if rng is not None:                                   # ragged / noisy edges
        q = rng.uniform(0, .04, (B, 1, 1))
        edge = np.zeros_like(img)
        for ax in (1, 2):
            for s in (1, -1):
                edge |= img != np.roll(img, s, ax)
        img = img ^ (edge & (rng.random(img.shape) < q))
    return img.astype(np.float32)

def sample_params(rng, B):
    m = rng.uniform(0, .07, B); m[rng.random(B) < .2] = 0
    p = rng.uniform(.2, .7, B); t = rng.uniform(.05, .25, B)
    return m, p, t

def batch(rng, B):
    m, p, t = sample_params(rng, B)
    x = render(m, p, t, rng)[..., None]
    y = np.stack([m/.07, (p-.45)/.25, (t-.15)/.1], 1).astype(np.float32)
    w = np.stack([np.ones(B), (m > 0).astype(float), np.ones(B)], 1).astype(np.float32)  # p is meaningless if m=0
    return x, y, w
