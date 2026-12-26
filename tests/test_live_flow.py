import json, re
import numpy as np
from src.live_flow import SOLVER_GRID, live_flow_html, solver_mask

def test_html_embeds_the_fields_and_both_modes():
    fields = np.zeros((3, 64, 64)); fields[0] = np.nan                 # NaN must never reach the page
    mask = np.zeros((64, 64)); mask[30:34, 16:48] = 1
    html = live_flow_html(fields, mask, 5.0, 50)
    blob = re.search(r"const D=(\{.*?\}),G=D\.g", html, re.S).group(1)
    data = json.loads(blob)                                            # valid JSON, so no NaN token
    assert data["g"] == 64 and len(data["u"]) == 64 * 64 and data["n"] == SOLVER_GRID and len(data["h"]) == SOLVER_GRID ** 2
    assert "Steady prediction" in html and "Time-dependent" in html

def test_solver_mask_places_the_body_between_x_0_and_x_1():
    comp = np.zeros((200, 600), np.uint8); comp[90:110, 100:500] = 1  # chord = 400 px
    m = solver_mask(comp, np.zeros((64, 64)))
    cols = np.where(m.any(0))[0]; n = SOLVER_GRID
    assert m.shape == (n, n) and m.sum() > 0
    assert abs(cols.min() - 0.25 * (n - 1)) < 3 and abs(cols.max() - 0.75 * (n - 1)) < 3
