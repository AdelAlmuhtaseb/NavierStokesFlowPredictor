import numpy as np
from src.aero import lift_coefficient

def plate():
    mask = np.zeros((64, 64)); mask[31:33, 16:48] = 1       # thin flat plate, 32 cells wide (about one chord)
    return mask

def test_uniform_pressure_gives_zero_lift():
    fields = np.zeros((3, 64, 64)); fields[2] = 0.7           # a closed body in uniform pressure feels no net force
    assert abs(lift_coefficient(fields, plate(), 5.0)) < 1e-9

def test_suction_above_and_pressure_below_gives_lift_equal_to_the_width():
    cp = np.zeros((64, 64)); cp[33, :] = -1.0; cp[30, :] = 1.0   # row above the plate = larger y
    fields = np.zeros((3, 64, 64)); fields[2] = cp
    assert np.isclose(lift_coefficient(fields, plate(), 0.0), 64 * (2 / 63), rtol=1e-9)

def test_lift_is_measured_perpendicular_to_the_flow():
    cp = np.zeros((64, 64)); cp[33, :] = -1.0; cp[30, :] = 1.0
    fields = np.zeros((3, 64, 64)); fields[2] = cp
    assert abs(lift_coefficient(fields, plate(), 90.0)) < 1e-9  # at 90 degrees the same force is drag, not lift
