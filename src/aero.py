"""Aerodynamic quantities derived from the model's predicted fields (numpy only).

lift_coefficient integrates the predicted pressure coefficient over every face where the body mask
touches fluid ("staircase" surface). Pressure forces only: there is no friction/viscous drag here.
Checked against thin-airfoil theory (see README_naca.md): lift-curve slope about 10-15 % below 2*pi per radian,
zero lift for a symmetric airfoil at 0 deg, and more lift with more camber.
"""
from __future__ import annotations

import numpy as np

THIN_AIRFOIL_SLOPE_PER_DEG = 2.0 * np.pi * np.pi / 180.0  # 0.1097 per degree


def lift_coefficient(fields: np.ndarray, mask: np.ndarray, alpha_deg: float) -> float:
    """Approximate Cl (chord = 1, freestream dynamic pressure = 1) from predicted Cp on the 64x64 grid.

    fields: (3, H, W) = [u/U, v/U, Cp]; mask: (H, W) with 1 = body. Rows are y = -1..1, columns x = -0.5..1.5.
    """
    cp = np.nan_to_num(np.asarray(fields[2], dtype=np.float64))
    body = np.asarray(mask) > 0.5
    h = 2.0 / (body.shape[0] - 1)
    fx = fy = 0.0
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # direction (x, y) from a body cell to its neighbour
        neighbour_is_body = np.roll(body, (-dj, -di), (0, 1))
        face = body & ~neighbour_is_body
        pressure = np.roll(cp, (-dj, -di), (0, 1))[face].sum()  # Cp in the fluid cell across each face
        fx -= pressure * h * di
        fy -= pressure * h * dj
    a = np.deg2rad(alpha_deg)
    return float(-fx * np.sin(a) + fy * np.cos(a))
