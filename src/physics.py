"""Discrete incompressibility diagnostics and an optional training penalty.

Incompressible flow has zero velocity divergence: du/dx + dv/dy = 0. On the 64 x 64 grid (rows are y, columns are x,
equal spacing `cell` = 2/63 in both directions) we estimate the divergence with central differences, only on "core" fluid
cells whose whole 3 x 3 neighbourhood is fluid, because the data is interpolated near the body surface.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def core_fluid(fluid: torch.Tensor) -> torch.Tensor:
    """(N,1,H,W) fluid mask -> 1 where the cell and all 8 neighbours are fluid."""
    return 1.0 - F.max_pool2d(1.0 - fluid, kernel_size=3, stride=1, padding=1)


def divergence(u: torch.Tensor, v: torch.Tensor, cell: float) -> torch.Tensor:
    """Central-difference du/dx + dv/dy on the interior: (N,1,H,W) -> (N,1,H-2,W-2)."""
    dudx = (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / (2.0 * cell)
    dvdy = (v[..., 2:, 1:-1] - v[..., :-2, 1:-1]) / (2.0 * cell)
    return dudx + dvdy


def divergence_stats(fields: torch.Tensor, fluid: torch.Tensor, cell: float):
    """Per sample, over core fluid cells. fields: (N,3,H,W) = u/U, v/U, Cp in physical units.
    Returns (mean |cell*div|, relative divergence), where relative = mean|div| / mean(|du/dx| + |dv/dy|):
    0 means the two velocity gradients cancel perfectly, 1 means they are as unbalanced as a pure source/sink."""
    u, v = fields[:, 0:1], fields[:, 1:2]
    dudx = (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / (2.0 * cell)
    dvdy = (v[..., 2:, 1:-1] - v[..., :-2, 1:-1]) / (2.0 * cell)
    core = core_fluid(fluid)[..., 1:-1, 1:-1]
    n = core.flatten(1).sum(1).clamp_min(1.0)
    mean_abs_div = ((dudx + dvdy).abs() * core).flatten(1).sum(1) / n
    mean_grad = ((dudx.abs() + dvdy.abs()) * core).flatten(1).sum(1) / n
    return cell * mean_abs_div, mean_abs_div / mean_grad.clamp_min(1e-12)


def divergence_penalty(pred_norm, fluid, mean, std, cell):
    """Mean squared (cell * divergence) of the de-normalised prediction, in units of the velocity std squared, so a
    weight of order 1 makes it comparable with the normalised field loss."""
    pred = pred_norm * std + mean
    div = divergence(pred[:, 0:1], pred[:, 1:2], cell)
    core = core_fluid(fluid)[..., 1:-1, 1:-1]
    scale = std[:, :2].mean() ** 2
    return (((cell * div) ** 2 * core).sum() / core.sum().clamp_min(1.0)) / scale
