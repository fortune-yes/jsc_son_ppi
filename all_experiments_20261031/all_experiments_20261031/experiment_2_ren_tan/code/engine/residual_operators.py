"""Discrete Dupire perturbations and residual diagnostics.

All perturbations are constructed in physical units.  Callers must standardize
the resulting tensors only after the flat extension or vertical bump is made.
This avoids mixing the path statistic update with feature normalization.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from common import SONPPDE


REN_MU_LOWER = -0.2
REN_MU_UPPER = 0.2
REN_A_LOWER = 0.04
REN_A_UPPER = 0.09


def _validate_prefix(prefix: Tensor) -> None:
    if prefix.ndim != 3 or prefix.shape[-1] != 3 or prefix.shape[1] < 1:
        raise ValueError(
            "prefix must have shape (batch, positive_length, 3), got "
            f"{tuple(prefix.shape)}"
        )
    if not torch.isfinite(prefix).all():
        raise ValueError("prefix contains non-finite values")


def ren_tan_stencil_paths(
    prefix: Tensor,
    horizontal_step: float,
    vertical_step: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return equally sized flat, positive-bump, and negative-bump paths.

    The Ren--Tan state is ``(t, X_t, I_t)`` with
    ``I_t = integral_0^t X_s ds``.  Flat extension updates
    ``I_{t+h}=I_t+X_t h``.  A Dupire vertical bump keeps ``I_t`` fixed.
    Extra terminal nodes on the bumped paths occur after the queried prefix and
    therefore do not alter the bumped value by non-anticipativity.
    """

    _validate_prefix(prefix)
    if horizontal_step <= 0.0 or vertical_step <= 0.0:
        raise ValueError("horizontal_step and vertical_step must be positive")

    endpoint = prefix[:, -1].clone()
    flat_endpoint = endpoint.clone()
    flat_endpoint[:, 0] += horizontal_step
    flat_endpoint[:, 2] += endpoint[:, 1] * horizontal_step
    flat = torch.cat((prefix, flat_endpoint[:, None]), dim=1)

    bumped_paths: list[Tensor] = []
    for sign in (1.0, -1.0):
        bumped = prefix.clone()
        bumped[:, -1, 1] += sign * vertical_step
        bumped_endpoint = bumped[:, -1].clone()
        bumped_flat = bumped_endpoint.clone()
        bumped_flat[:, 0] += horizontal_step
        bumped_flat[:, 2] += bumped_endpoint[:, 1] * horizontal_step
        bumped_paths.append(torch.cat((bumped, bumped_flat[:, None]), dim=1))
    return flat, bumped_paths[0], bumped_paths[1]


def asian_flat_endpoint(endpoint: Tensor, horizontal_step: float) -> Tensor:
    """Flat-extend ``(t,S_t,A_t)`` using the continuous log-integral state."""

    if endpoint.ndim != 2 or endpoint.shape[-1] != 3:
        raise ValueError("endpoint must have shape (batch, 3)")
    if horizontal_step <= 0.0:
        raise ValueError("horizontal_step must be positive")
    t, spot, average = endpoint.unbind(dim=-1)
    if torch.any(spot <= 0.0) or torch.any(average <= 0.0):
        raise ValueError("Asian spot and geometric average must stay positive")
    integral = torch.where(t > 0.0, t * torch.log(average), torch.zeros_like(t))
    next_t = t + horizontal_step
    next_integral = integral + torch.log(spot) * horizontal_step
    next_average = torch.exp(next_integral / next_t)
    return torch.stack((next_t, spot, next_average), dim=-1)


def asian_vertical_endpoint(endpoint: Tensor, vertical_step: float) -> tuple[Tensor, Tensor]:
    """Apply positive/negative Dupire bumps to ``(t,S_t,A_t)``.

    At positive times the past log-integral, hence ``A_t``, is held fixed.  At
    time zero we use the convention ``A_0=S_0`` for the bumped stopped path.
    """

    if vertical_step <= 0.0:
        raise ValueError("vertical_step must be positive")
    t, spot, average = endpoint.unbind(dim=-1)
    if torch.any(spot - vertical_step <= 0.0):
        raise ValueError("vertical_step would create a non-positive spot")
    outputs: list[Tensor] = []
    for sign in (1.0, -1.0):
        bumped_spot = spot + sign * vertical_step
        bumped_average = torch.where(t > 0.0, average, bumped_spot)
        outputs.append(torch.stack((t, bumped_spot, bumped_average), dim=-1))
    return outputs[0], outputs[1]


def asian_stencil_paths(
    prefix: Tensor,
    horizontal_step: float,
    vertical_step: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct continuous-statistic Asian flat and vertical perturbations."""

    _validate_prefix(prefix)
    endpoint = prefix[:, -1]
    flat_endpoint = asian_flat_endpoint(endpoint, horizontal_step)
    flat = torch.cat((prefix, flat_endpoint[:, None]), dim=1)
    plus_endpoint, minus_endpoint = asian_vertical_endpoint(endpoint, vertical_step)
    bumped_paths: list[Tensor] = []
    for bumped_endpoint in (plus_endpoint, minus_endpoint):
        bumped = prefix.clone()
        bumped[:, -1] = bumped_endpoint
        bumped_flat = asian_flat_endpoint(bumped_endpoint, horizontal_step)
        bumped_paths.append(torch.cat((bumped, bumped_flat[:, None]), dim=1))
    return flat, bumped_paths[0], bumped_paths[1]


def common_branch_noise(
    model: "SONPPDE",
    branch_samples: int,
    batch: int,
    length: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw common auxiliary normals for a three-member finite-difference stencil.

    The last two position entries are made identical, pairing the current and
    flat-extended endpoint.  The caller repeats this tensor over the three path
    groups so the current, positive, and negative vertical endpoints also share
    auxiliary increments.
    """

    if branch_samples < 1 or batch < 1 or length < 2:
        raise ValueError("branch_samples, batch, and length must be positive")
    noise = torch.randn(
        branch_samples,
        model.branch_steps,
        batch,
        length,
        model.noise_dim,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    noise[:, :, :, -1] = noise[:, :, :, -2]
    return noise


def ren_tan_source_torch(x: Tensor, running_integral: Tensor) -> Tensor:
    q = x + running_integral
    sin_q = torch.sin(q)
    cos_q = torch.cos(q)
    return (
        x * sin_q
        + REN_MU_UPPER * torch.relu(sin_q)
        - REN_MU_LOWER * torch.relu(-sin_q)
        + 0.5 * REN_A_LOWER * torch.relu(cos_q)
        - 0.5 * REN_A_UPPER * torch.relu(-cos_q)
    )


def ren_tan_residual_from_values(
    current: Tensor,
    flat: Tensor,
    positive: Tensor,
    negative: Tensor,
    x: Tensor,
    running_integral: Tensor,
    horizontal_step: float,
    vertical_step: float,
) -> Tensor:
    """Evaluate the finite-difference Ren--Tan residual in physical units."""

    d_t = (flat - current) / horizontal_step
    d_x = (positive - negative) / (2.0 * vertical_step)
    d_xx = (positive - 2.0 * current + negative) / vertical_step**2
    mu_term = torch.minimum(REN_MU_LOWER * d_x, REN_MU_UPPER * d_x)
    a_term = torch.maximum(0.5 * REN_A_LOWER * d_xx, 0.5 * REN_A_UPPER * d_xx)
    return (
        -d_t
        - mu_term
        - a_term
        - ren_tan_source_torch(x, running_integral)
    )


def exact_ren_tan_stencil_residual(
    x: np.ndarray,
    running_integral: np.ndarray,
    horizontal_step: float,
    vertical_step: float,
) -> np.ndarray:
    """Residual of the analytic solution under the implemented stencil."""

    x = np.asarray(x, dtype=np.float64)
    running_integral = np.asarray(running_integral, dtype=np.float64)
    q = x + running_integral
    current = np.cos(q)
    flat = np.cos(x + running_integral + x * horizontal_step)
    positive = np.cos(q + vertical_step)
    negative = np.cos(q - vertical_step)
    d_t = (flat - current) / horizontal_step
    d_x = (positive - negative) / (2.0 * vertical_step)
    d_xx = (positive - 2.0 * current + negative) / vertical_step**2
    mu_term = np.minimum(REN_MU_LOWER * d_x, REN_MU_UPPER * d_x)
    a_term = np.maximum(0.5 * REN_A_LOWER * d_xx, 0.5 * REN_A_UPPER * d_xx)
    source = (
        x * np.sin(q)
        + REN_MU_UPPER * np.maximum(np.sin(q), 0.0)
        - REN_MU_LOWER * np.maximum(-np.sin(q), 0.0)
        + 0.5 * REN_A_LOWER * np.maximum(np.cos(q), 0.0)
        - 0.5 * REN_A_UPPER * np.maximum(-np.cos(q), 0.0)
    )
    return -d_t - mu_term - a_term - source


def residual_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "rmse": float(math.sqrt(np.mean(values**2))),
        "mae": float(np.mean(np.abs(values))),
        "maximum_absolute": float(np.max(np.abs(values))),
        "mean": float(np.mean(values)),
    }
