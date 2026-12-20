"""Is the NACA equation we fitted to this image actually trustworthy?

The geometric fit (estimate_naca_parameters in appv2.py) always returns three numbers, even for a
rectangle. This module measures how far the fitted NACA outline is from the real outline in the image
(mean edge distance, in % of chord) and says whether to believe it.

Calibrated on synthetic images (see README_naca.md): real NACA airfoils with noise/tilt scored <= 0.21 % of chord;
rectangles, ellipses, diamonds, wedges, blobs, fish and mirrored airfoils all scored >= 0.85 %.
"""
import numpy as np

GOOD_MAX = 0.35      # % chord
ROUGH_MAX = 0.60     # % chord; above this the shape is not a NACA 4-digit airfoil

def profile_error(fit: dict) -> float:
    """Mean distance (% of chord) between the measured upper/lower edges and the fitted NACA edges."""
    x = fit["x_measured"]; region = (x >= 0.05) & (x <= 0.95)
    up = np.interp(x, fit["x_upper_fit"], fit["y_upper_fit"])
    lo = np.interp(x, fit["x_lower_fit"], fit["y_lower_fit"])
    err = (np.abs(fit["upper_measured"] - up) + np.abs(fit["lower_measured"] - lo)) / 2
    return float(np.mean(err[region]) * 100.0)

def assess_fit(fit: dict) -> dict:
    """-> {verdict: 'good'|'rough'|'reject', error_pct, reason}"""
    err = profile_error(fit)
    if fit.get("naca_code") is None:
        return dict(verdict="reject", error_pct=err, reason=(
            "the fitted camber or thickness falls outside what a standard four-digit NACA code can express"))
    if err <= GOOD_MAX: return dict(verdict="good", error_pct=err, reason="")
    if err <= ROUGH_MAX: return dict(verdict="rough", error_pct=err, reason=(
        f"the outline differs from the fitted NACA shape by {err:.2f}% of the chord, so the code is approximate"))
    return dict(verdict="reject", error_pct=err, reason=(
        f"the outline differs from the closest NACA four-digit shape by {err:.2f}% of the chord "
        f"(real NACA airfoils are within about {GOOD_MAX:.2f}%)"))
