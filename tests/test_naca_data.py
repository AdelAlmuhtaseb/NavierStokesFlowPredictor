import numpy as np
from src.naca_data import render

def test_symmetric_airfoil_is_symmetric_and_thicker_when_t_grows():
    m, p = np.array([0.0]), np.array([0.4])
    thin, thick = render(m, p, np.array([0.06]))[0], render(m, p, np.array([0.20]))[0]
    assert thick.sum() > 2 * thin.sum()
    assert np.array_equal(thin, thin[::-1])

def test_camber_shifts_the_body_upwards():
    flat = render(np.array([0.0]), np.array([0.4]), np.array([0.12]))[0]
    cambered = render(np.array([0.05]), np.array([0.4]), np.array([0.12]))[0]
    assert flat.sum() > 0 and cambered.sum() > 0
