import math
import pytest
torch = pytest.importorskip("torch")
from src.physics import core_fluid, divergence, divergence_penalty, divergence_stats

CELL = 2.0 / 63

def grid():
    j, i = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")   # rows = y, columns = x
    return i * CELL - 0.5, j * CELL - 1.0

def test_divergence_of_a_pure_source_field_is_one():
    x, y = grid()
    div = divergence(x[None, None], 0 * y[None, None], CELL)
    assert torch.allclose(div, torch.ones_like(div), atol=1e-4)

def test_stream_function_flow_is_divergence_free():
    x, y = grid()
    u = math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y); v = -math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    assert divergence(u[None, None], v[None, None], CELL).abs().max() < 0.02

def test_core_fluid_stays_away_from_the_body():
    fluid = torch.ones(1, 1, 64, 64); fluid[..., 30:34, 20:40] = 0
    core = core_fluid(fluid)
    assert core[..., 31, 25] == 0 and core[..., 29, 25] == 0 and core[..., 27, 25] == 1

def test_penalty_is_zero_for_divergence_free_and_positive_otherwise():
    x, y = grid(); fluid = torch.ones(1, 1, 64, 64); mean = torch.zeros(1, 3, 1, 1); std = torch.ones(1, 3, 1, 1)
    free = torch.stack([math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y), -math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y), 0 * x])[None]
    source = torch.stack([x, 0 * x, 0 * x])[None]
    assert divergence_penalty(free, fluid, mean, std, CELL) < 1e-6
    assert divergence_penalty(source, fluid, mean, std, CELL) > 1e-4
    _, rel = divergence_stats(source, fluid, CELL)
    assert float(rel) > 0.9                    # a pure source is maximally unbalanced
