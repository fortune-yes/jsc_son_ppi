"""Equations (5.1)--(5.3) and continuous geometric Asian pricing.

(5.2) and (5.3) describe the SAME robust-utility problem. They must not be
counted as independent mathematical benchmarks. Reference values are accessed
only by reference_values(), after residual training and checkpoint selection.
"""
from __future__ import annotations

import numpy as np
import torch
import ren_tan_robust_utility_common as robust
import geometric_asian_four_methods as asian
from residual_operators import ren_tan_source_torch

CASES = ("rt51", "rt52", "rt53", "asian")
DESCRIPTIONS = {
    "rt51": "Ren-Tan (5.1): manufactured stochastic-game PPDE",
    "rt52": "Ren-Tan (5.2): robust-utility PPDE, full path encoder",
    "rt53": "Ren-Tan (5.3): same robust utility, state-lift SON control",
    "asian": "Continuously monitored geometric Asian call",
}


def sample_paths(case, size, steps, rng):
    """Sample endpoints AND exact integrated Brownian bridges, without labels."""
    if case not in CASES:
        raise ValueError(case)
    dt = 1.0 / steps
    dw = np.sqrt(dt) * rng.standard_normal((size, steps))
    bridge = np.sqrt(dt**3 / 12) * rng.standard_normal((size, steps))
    x = np.zeros((size, steps + 1))
    drift = asian.R - 0.5 * asian.SIGMA**2 if case == "asian" else 0.0
    x[:, 1:] = np.cumsum(drift * dt + 0.2 * dw, axis=1)
    area = np.zeros_like(x)
    area[:, 1:] = np.cumsum(dt * x[:, :-1] + 0.5 * drift * dt**2
                            + 0.2 * (0.5 * dt * dw + bridge), axis=1)
    t = np.broadcast_to(np.linspace(0, 1, steps + 1), x.shape)
    if case == "asian":
        avg = np.ones_like(x)
        avg[:, 1:] = np.exp(area[:, 1:] / t[:, 1:])
        return np.stack((t, np.exp(x), avg), axis=-1)
    return np.stack((t, x, area), axis=-1)


def terminal_values(case, paths):
    end = paths[:, -1]
    if case == "rt51":
        return np.cos(end[:, 1] + end[:, 2])
    if case in ("rt52", "rt53"):
        return np.clip(end[:, 2], robust.K1, robust.K2)
    return np.maximum(end[:, 2] - asian.STRIKE, 0)


def make_splits(case, sizes, steps, seed):
    rng = np.random.default_rng(seed)
    return {name: sample_paths(case, n, steps, rng)
            for name, n in zip(("train", "validation", "test"), sizes)}


def reference_values(case, paths, reference=None):
    if case == "rt51":
        return np.cos(paths[:, :, 1] + paths[:, :, 2])
    if case in ("rt52", "rt53"):
        if reference is None:
            raise ValueError("A separately computed reference grid is required")
        return robust.reference_labels(paths, reference)
    t, s, a = np.moveaxis(paths, -1, 0)
    return asian.conditional_geometric_asian_price(t, s, t * np.log(a),
                number_of_steps=paths.shape[1] - 1, target_mode="continuous")


def residual_from_derivatives(case, end, value, horizontal, dx, dxx, dy=None):
    if case == "rt51":
        return (-horizontal - torch.minimum(-0.2 * dx, 0.2 * dx)
                - torch.maximum(0.02 * dxx, 0.045 * dxx)
                - ren_tan_source_torch(end[:, 1], end[:, 2]))
    if case in ("rt52", "rt53"):
        transport = end[:, 1] * dy if case == "rt53" else 0.0
        return -horizontal - transport - robust.hamiltonian_torch(dx, dxx)
    s = end[:, 1]
    return horizontal + asian.R * s * dx + 0.5 * asian.SIGMA**2 * s**2 * dxx - asian.R * value
