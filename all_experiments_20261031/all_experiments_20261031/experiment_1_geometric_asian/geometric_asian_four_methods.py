"""Experiment 1: supervised geometric-Asian architecture benchmark.

This is the supplied runnable source; an exact match to the historical
PDF table is not established (see README_GEOMETRIC_ASIAN.md).  It simulates Black--Scholes paths, constructs exact conditional price
labels at every prefix, and compares PDGM, Sig-LSTM, NRDE, and SON-PPDE.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from common import TrainingConfig, parse_methods, run_benchmark


R = 0.05
SIGMA = 0.2
T = 1.0
STRIKE = 1.0
S0 = 1.0


def normal_cdf(values: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float64))
    return torch.special.ndtr(tensor).numpy()


def conditional_geometric_asian_price(
    times: np.ndarray,
    spot: np.ndarray,
    observed_log_integral: np.ndarray,
    *,
    number_of_steps: int,
    target_mode: Literal["continuous", "trapezoidal"] = "continuous",
    r: float = R,
    sigma: float = SIGMA,
    maturity: float = T,
    strike: float = STRIKE,
) -> np.ndarray:
    """Exact lognormal conditional value at all observed prefixes.

    ``continuous`` uses the conditional-price formula in the manuscript.  ``trapezoidal``
    replaces the remaining-integral variance by its exact grid counterpart,
    making the labels exactly consistent with the trapezoidal terminal payoff.
    Both modes have the same conditional mean.
    """

    times = np.broadcast_to(times, spot.shape)
    delta = maturity - times
    safe_spot = np.maximum(spot, np.finfo(np.float64).tiny)
    mean_log_average = (
        observed_log_integral
        + delta * np.log(safe_spot)
        + 0.5 * (r - 0.5 * sigma**2) * delta**2
    ) / maturity
    if target_mode == "continuous":
        variance = sigma**2 * delta**3 / (3.0 * maturity**2)
    elif target_mode == "trapezoidal":
        dt = maturity / number_of_steps
        variance = sigma**2 * (
            delta**3 / 3.0 - delta * dt**2 / 12.0
        ) / maturity**2
        variance = np.maximum(variance, 0.0)
    else:
        raise ValueError(f"Unknown target mode {target_mode!r}")

    values = np.empty_like(spot)
    interior = delta > 1.0e-14
    sqrt_variance = np.sqrt(variance[interior])
    d1 = (
        mean_log_average[interior] - math.log(strike) + variance[interior]
    ) / sqrt_variance
    d2 = d1 - sqrt_variance
    values[interior] = np.exp(-r * delta[interior]) * (
        np.exp(mean_log_average[interior] + 0.5 * variance[interior])
        * normal_cdf(d1)
        - strike * normal_cdf(d2)
    )
    maturity_points = ~interior
    geometric_average_at_maturity = np.exp(
        observed_log_integral[maturity_points] / maturity
    )
    values[maturity_points] = np.maximum(
        geometric_average_at_maturity - strike, 0.0
    )
    return values


def continuous_time_zero_value() -> float:
    times = np.array([0.0], dtype=np.float64)
    spot = np.array([[S0]], dtype=np.float64)
    integral = np.zeros_like(spot)
    return float(
        conditional_geometric_asian_price(
            times, spot, integral, number_of_steps=30, target_mode="continuous"
        )[0, 0]
    )


def trapezoidal_time_zero_value(number_of_steps: int) -> float:
    drift = R - 0.5 * SIGMA**2
    mean = math.log(S0) + 0.5 * drift * T
    variance = SIGMA**2 * T * (1.0 / 3.0 - 1.0 / (12.0 * number_of_steps**2))
    sqrt_variance = math.sqrt(variance)
    d1 = (mean - math.log(STRIKE) + variance) / sqrt_variance
    d2 = d1 - sqrt_variance
    cdf = lambda value: 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))
    return math.exp(-R * T) * (
        math.exp(mean + 0.5 * variance) * cdf(d1) - STRIKE * cdf(d2)
    )


def simulate_split(
    number_of_paths: int,
    number_of_steps: int,
    rng: np.random.Generator,
    target_mode: Literal["continuous", "trapezoidal"],
) -> tuple[np.ndarray, np.ndarray]:
    dt = T / number_of_steps
    normal_increments = rng.standard_normal((number_of_paths, number_of_steps))
    log_increments = (R - 0.5 * SIGMA**2) * dt + SIGMA * math.sqrt(dt) * normal_increments
    log_spot = np.empty((number_of_paths, number_of_steps + 1), dtype=np.float64)
    log_spot[:, 0] = math.log(S0)
    log_spot[:, 1:] = math.log(S0) + np.cumsum(log_increments, axis=1)
    spot = np.exp(log_spot)

    observed_integral = np.zeros_like(spot)
    trapezoids = 0.5 * dt * (log_spot[:, :-1] + log_spot[:, 1:])
    observed_integral[:, 1:] = np.cumsum(trapezoids, axis=1)
    times = np.linspace(0.0, T, number_of_steps + 1, dtype=np.float64)
    average = np.empty_like(spot)
    average[:, 0] = S0
    average[:, 1:] = np.exp(observed_integral[:, 1:] / times[None, 1:])
    time_channel = np.broadcast_to(times, spot.shape)
    features = np.stack((time_channel, spot, average), axis=-1)
    targets = conditional_geometric_asian_price(
        times,
        spot,
        observed_integral,
        number_of_steps=number_of_steps,
        target_mode=target_mode,
    )
    return features, targets


def make_data(
    number_of_steps: int,
    split_sizes: tuple[int, int, int],
    seed: int,
    target_mode: Literal["continuous", "trapezoidal"],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train_size, validation_size, test_size = split_sizes
    return {
        "train": simulate_split(train_size, number_of_steps, rng, target_mode),
        "validation": simulate_split(validation_size, number_of_steps, rng, target_mode),
        "test": simulate_split(test_size, number_of_steps, rng, target_mode),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated subset of PDGM,Sig-LSTM,NRDE,SON-PPDE, or 'all'.",
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-mode",
        choices=("continuous", "trapezoidal"),
        default="continuous",
        help="Paper formula (continuous) or grid-consistent exact labels.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small two-epoch smoke test instead of the paper-sized protocol.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override all epoch budgets.")
    parser.add_argument(
        "--eval-branches",
        type=int,
        default=None,
        help="Override SON-PPDE evaluation samples (paper: 64).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "geometric_asian",
    )
    return parser


def main() -> dict[str, Any]:
    args = build_argument_parser().parse_args()
    if args.quick:
        number_of_steps = 8
        split_sizes = (128, 64, 64)
        baseline_epochs = son_epochs = 2
        patience = 2
        k_evaluation = 4
    else:
        number_of_steps = 30
        split_sizes = (1536, 384, 512)
        baseline_epochs, son_epochs = 60, 80
        patience = 10
        k_evaluation = 64
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be positive")
        baseline_epochs = son_epochs = args.epochs
    if args.eval_branches is not None:
        if args.eval_branches < 1:
            raise ValueError("--eval-branches must be positive")
        k_evaluation = args.eval_branches

    config = TrainingConfig(
        latent_dim=64,
        hidden_width=128,
        batch_size=64,
        baseline_epochs=baseline_epochs,
        son_epochs=son_epochs,
        patience=patience,
        branch_tau=0.2,
        branch_noise_dim=8,
        branch_steps=2,
        k_train=1,
        k_validation=4,
        k_evaluation=k_evaluation,
        seed=args.seed,
        device=args.device,
    )
    data = make_data(number_of_steps, split_sizes, args.seed, args.target_mode)
    continuous_reference = continuous_time_zero_value()
    trapezoidal_reference = trapezoidal_time_zero_value(number_of_steps)
    initial_reference = (
        continuous_reference
        if args.target_mode == "continuous"
        else trapezoidal_reference
    )
    metadata = {
        "pricing_ppde": "D_t u+r*S_t*D_omega u+0.5*sigma^2*S_t^2*D_omega^2 u-r*u=0",
        "payoff": "max(exp(integral_0^T log(S_s) ds / T)-K, 0)",
        "r": R,
        "sigma": SIGMA,
        "T": T,
        "strike": STRIKE,
        "S0": S0,
        "number_of_steps": number_of_steps,
        "target_mode": args.target_mode,
        "continuous_time_zero_reference": continuous_reference,
        "trapezoidal_time_zero_reference": trapezoidal_reference,
        "split_sizes": {
            "train": split_sizes[0],
            "validation": split_sizes[1],
            "test": split_sizes[2],
        },
        "quick_mode": args.quick,
    }
    return run_benchmark(
        experiment_name="Geometric-Asian Black-Scholes benchmark",
        raw_data=data,
        config=config,
        methods=parse_methods(args.methods),
        output_directory=args.output_dir,
        initial_reference=initial_reference,
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
