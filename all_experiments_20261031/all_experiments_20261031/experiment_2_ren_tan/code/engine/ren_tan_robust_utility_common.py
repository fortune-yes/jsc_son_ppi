"""Shared utilities for Ren--Tan's second (robust-utility) PPDE example.

The Markovian lift uses ``(t, X_t, A_t)`` with
``A_t = integral_0^t X_s ds``.  A monotone-style explicit finite-difference
solver supplies an independently generated reference surface for supervised
training and post-training evaluation.  The SON residual experiment does not
use that surface in its optimizer or checkpoint selector.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


T = 1.0
K1 = -0.2
K2 = 0.2
A_LOWER = 0.04
A_UPPER = 0.09
B = 0.05
X0 = 0.0
SIMULATION_VARIANCE = 0.04
DOMAIN_HALF_WIDTH = 0.8


def terminal_payoff(running_integral: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Return ``K1 + (A-K1)^+ - (A-K2)^+ = clip(A,K1,K2)``."""

    if isinstance(running_integral, Tensor):
        return torch.clamp(running_integral, min=K1, max=K2)
    return np.clip(np.asarray(running_integral), K1, K2)


def generator_numpy(z: np.ndarray, a: float) -> np.ndarray:
    root_a = np.sqrt(a)
    negative_part = np.maximum(-(root_a * z + B / root_a), 0.0)
    return 0.5 * negative_part**2 - B * z - B**2 / (2.0 * a)


def generator_torch(z: Tensor, a: float) -> Tensor:
    root_a = float(np.sqrt(a))
    negative_part = torch.relu(-(root_a * z + B / root_a))
    return 0.5 * negative_part.square() - B * z - B**2 / (2.0 * a)


def hamiltonian_numpy(z: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Evaluate the exact volatility maximum.

    For fixed ``(z,gamma)`` the Hamiltonian is piecewise convex/linear in
    ``a`` and therefore reaches its maximum at one of the two interval ends.
    """

    lower = 0.5 * A_LOWER * gamma - generator_numpy(z, A_LOWER)
    upper = 0.5 * A_UPPER * gamma - generator_numpy(z, A_UPPER)
    return np.maximum(lower, upper)


def hamiltonian_torch(z: Tensor, gamma: Tensor) -> Tensor:
    lower = 0.5 * A_LOWER * gamma - generator_torch(z, A_LOWER)
    upper = 0.5 * A_UPPER * gamma - generator_torch(z, A_UPPER)
    return torch.maximum(lower, upper)


@dataclass(frozen=True)
class ReferenceSolution:
    times: np.ndarray
    x_grid: np.ndarray
    integral_grid: np.ndarray
    values: np.ndarray
    internal_steps: int

    @property
    def initial_value(self) -> float:
        return float(
            bilinear_interpolate(
                self.values[0],
                self.x_grid,
                self.integral_grid,
                np.asarray([0.0]),
                np.asarray([0.0]),
            )[0]
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            times=self.times,
            x_grid=self.x_grid,
            integral_grid=self.integral_grid,
            values=self.values,
            internal_steps=np.asarray(self.internal_steps),
            initial_value=np.asarray(self.initial_value),
        )


def solve_reference(
    number_of_observation_steps: int,
    *,
    spatial_points: int = 121,
    internal_steps: int = 800,
    domain_half_width: float = DOMAIN_HALF_WIDTH,
) -> ReferenceSolution:
    """Solve the two-dimensional Markov lift on a uniform grid.

    The forward time-to-maturity equation is advanced explicitly.  Advection
    uses an upwind derivative, diffusion uses centered differences, the
    volatility maximization is exact at the two endpoints, and the fictive
    boundary conditions match Ren and Tan: zero normal derivative in ``x``
    and values ``K1``/``K2`` at the two integral boundaries.
    """

    if number_of_observation_steps < 1:
        raise ValueError("number_of_observation_steps must be positive")
    if spatial_points < 5 or spatial_points % 2 == 0:
        raise ValueError("spatial_points must be an odd integer >= 5")
    if internal_steps < number_of_observation_steps:
        raise ValueError("internal_steps must cover the observation grid")
    if internal_steps % number_of_observation_steps:
        raise ValueError("internal_steps must be divisible by observation steps")

    x_grid = np.linspace(-domain_half_width, domain_half_width, spatial_points)
    integral_grid = np.linspace(
        -domain_half_width, domain_half_width, spatial_points
    )
    dx = float(x_grid[1] - x_grid[0])
    dy = float(integral_grid[1] - integral_grid[0])
    dt = T / internal_steps
    diffusion_cfl = A_UPPER * dt / dx**2
    advection_cfl = domain_half_width * dt / dy
    if diffusion_cfl > 1.0 + 1.0e-12 or advection_cfl > 1.0 + 1.0e-12:
        raise ValueError(
            "Unstable explicit reference grid: "
            f"diffusion CFL={diffusion_cfl:.3f}, advection CFL={advection_cfl:.3f}"
        )

    values = np.empty(
        (number_of_observation_steps + 1, spatial_points, spatial_points),
        dtype=np.float64,
    )
    current = np.broadcast_to(
        terminal_payoff(integral_grid)[None, :],
        (spatial_points, spatial_points),
    ).copy()
    values[-1] = current
    storage_stride = internal_steps // number_of_observation_steps

    x_column = x_grid[:, None]
    for maturity_step in range(1, internal_steps + 1):
        # Fictive boundary conditions are imposed before every stencil.
        current[0] = current[1]
        current[-1] = current[-2]
        current[:, 0] = K1
        current[:, -1] = K2

        padded_x = np.pad(current, ((1, 1), (0, 0)), mode="edge")
        d_x = (padded_x[2:] - padded_x[:-2]) / (2.0 * dx)
        d_xx = (padded_x[2:] - 2.0 * padded_x[1:-1] + padded_x[:-2]) / dx**2

        # In v_tau = x v_y + H, the transport speed in standard form is -x.
        forward_y = (current[:, 2:] - current[:, 1:-1]) / dy
        backward_y = (current[:, 1:-1] - current[:, :-2]) / dy
        d_y = np.where(x_column >= 0.0, forward_y, backward_y)

        updated = current.copy()
        updated[:, 1:-1] = current[:, 1:-1] + dt * (
            x_column * d_y
            + hamiltonian_numpy(d_x[:, 1:-1], d_xx[:, 1:-1])
        )
        updated[0] = updated[1]
        updated[-1] = updated[-2]
        updated[:, 0] = K1
        updated[:, -1] = K2
        if not np.isfinite(updated).all():
            raise FloatingPointError(
                f"Reference solve became non-finite at step {maturity_step}"
            )
        current = updated

        if maturity_step % storage_stride == 0:
            time_index = number_of_observation_steps - maturity_step // storage_stride
            values[time_index] = current

    return ReferenceSolution(
        times=np.linspace(0.0, T, number_of_observation_steps + 1),
        x_grid=x_grid,
        integral_grid=integral_grid,
        values=values,
        internal_steps=internal_steps,
    )


def bilinear_interpolate(
    surface: np.ndarray,
    x_grid: np.ndarray,
    integral_grid: np.ndarray,
    x: np.ndarray,
    running_integral: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate one ``(x, integral)`` reference surface."""

    x = np.asarray(x, dtype=np.float64)
    running_integral = np.asarray(running_integral, dtype=np.float64)
    x_clipped = np.clip(x, x_grid[0], x_grid[-1])
    y_clipped = np.clip(running_integral, integral_grid[0], integral_grid[-1])
    ix = np.clip(np.searchsorted(x_grid, x_clipped) - 1, 0, len(x_grid) - 2)
    iy = np.clip(
        np.searchsorted(integral_grid, y_clipped) - 1,
        0,
        len(integral_grid) - 2,
    )
    wx = (x_clipped - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix])
    wy = (y_clipped - integral_grid[iy]) / (
        integral_grid[iy + 1] - integral_grid[iy]
    )
    return (
        (1.0 - wx) * (1.0 - wy) * surface[ix, iy]
        + wx * (1.0 - wy) * surface[ix + 1, iy]
        + (1.0 - wx) * wy * surface[ix, iy + 1]
        + wx * wy * surface[ix + 1, iy + 1]
    )


def simulate_paths(
    number_of_paths: int,
    number_of_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    dt = T / number_of_steps
    increments = np.sqrt(SIMULATION_VARIANCE * dt) * rng.standard_normal(
        (number_of_paths, number_of_steps)
    )
    x = np.empty((number_of_paths, number_of_steps + 1), dtype=np.float64)
    x[:, 0] = X0
    x[:, 1:] = X0 + np.cumsum(increments, axis=1)
    running_integral = np.zeros_like(x)
    running_integral[:, 1:] = np.cumsum(
        0.5 * dt * (x[:, :-1] + x[:, 1:]), axis=1
    )
    times = np.broadcast_to(
        np.linspace(0.0, T, number_of_steps + 1), x.shape
    )
    return np.stack((times, x, running_integral), axis=-1)


def reference_labels(features: np.ndarray, reference: ReferenceSolution) -> np.ndarray:
    if features.ndim != 3 or features.shape[-1] != 3:
        raise ValueError("features must have shape (paths, times, 3)")
    if features.shape[1] != len(reference.times):
        raise ValueError("feature and reference time grids differ")
    labels = np.empty(features.shape[:2], dtype=np.float64)
    for time_index in range(features.shape[1]):
        labels[:, time_index] = bilinear_interpolate(
            reference.values[time_index],
            reference.x_grid,
            reference.integral_grid,
            features[:, time_index, 1],
            features[:, time_index, 2],
        )
    labels[:, -1] = terminal_payoff(features[:, -1, 2])
    return labels


def make_supervised_data(
    number_of_steps: int,
    split_sizes: tuple[int, int, int],
    seed: int,
    reference: ReferenceSolution,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    output: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split, size in zip(("train", "validation", "test"), split_sizes):
        features = simulate_paths(size, number_of_steps, rng)
        output[split] = (features, reference_labels(features, reference))
    return output


def robust_residual_from_values(
    current: Tensor,
    flat: Tensor,
    positive: Tensor,
    negative: Tensor,
    horizontal_step: float,
    vertical_step: float,
) -> Tensor:
    d_t = (flat - current) / horizontal_step
    d_x = (positive - negative) / (2.0 * vertical_step)
    d_xx = (positive - 2.0 * current + negative) / vertical_step**2
    return -d_t - hamiltonian_torch(d_x, d_xx)
