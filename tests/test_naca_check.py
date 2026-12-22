import numpy as np
from src.naca_check import assess_fit, profile_error

def fit(edge_error, code="NACA 2412"):
    x = np.linspace(0.02, 0.98, 121); half = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    return dict(x_measured=x, x_upper_fit=x, x_lower_fit=x, y_upper_fit=half, y_lower_fit=-half,
                upper_measured=half + edge_error, lower_measured=-half - edge_error, naca_code=code)

def test_error_is_reported_in_percent_of_chord():
    assert np.isclose(profile_error(fit(0.002)), 0.2, atol=1e-9)

def test_good_rough_and_rejected_shapes():
    assert assess_fit(fit(0.001))["verdict"] == "good"
    assert assess_fit(fit(0.0045))["verdict"] == "rough"
    assert assess_fit(fit(0.02))["verdict"] == "reject"

def test_no_standard_code_means_no_equation():
    assert assess_fit(fit(0.0, code=None))["verdict"] == "reject"
