"""Experiment 1: Ren--Tan manufactured-solution PPDE.

This is a runnable reconstruction from the numerical protocol in the supplied
paper.  It trains PDGM, Sig-LSTM, NRDE, and SON-PPDE with a common exact
all-prefix regression target u(t,omega)=cos(omega_t+integral_0^t omega_s ds).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from common import TrainingConfig, parse_methods, run_benchmark


MU_LOWER = -0.2
MU_UPPER = 0.2
A_LOWER = 0.04
A_UPPER = 0.09
T = 1.0
X0 = 0.0
SIMULATION_VARIANCE = 0.04


def exact_solution(x: np.ndarray, running_integral: np.ndarray) -> np.ndarray:
    """Manufactured solution u(t,omega)=cos(omega_t+bar(omega)_t)."""

    return np.cos(x + running_integral)


def terminal_payoff(x: np.ndarray, running_integral: np.ndarray) -> np.ndarray:
    return np.cos(x + running_integral)


def manufactured_source(
    x: np.ndarray,
    running_integral: np.ndarray,
    mu_lower: float = MU_LOWER,
    mu_upper: float = MU_UPPER,
    a_lower: float = A_LOWER,
    a_upper: float = A_UPPER,
) -> np.ndarray:
    """Right-hand side f from equation (4.3) of the supplied manuscript."""

    q = x + running_integral
    sin_q = np.sin(q)
    cos_q = np.cos(q)
    positive = lambda value: np.maximum(value, 0.0)
    negative = lambda value: np.maximum(-value, 0.0)
    return (
        x * sin_q
        + mu_upper * positive(sin_q)
        - mu_lower * negative(sin_q)
        + 0.5 * a_lower * positive(cos_q)
        - 0.5 * a_upper * negative(cos_q)
    )


def simulate_split(
    number_of_paths: int,
    number_of_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    dt = T / number_of_steps
    increments = np.sqrt(SIMULATION_VARIANCE * dt) * rng.standard_normal(
        (number_of_paths, number_of_steps)
    )
    x = np.empty((number_of_paths, number_of_steps + 1), dtype=np.float64)
    x[:, 0] = X0
    x[:, 1:] = X0 + np.cumsum(increments, axis=1)

    running_integral = np.zeros_like(x)
    trapezoids = 0.5 * dt * (x[:, :-1] + x[:, 1:])
    running_integral[:, 1:] = np.cumsum(trapezoids, axis=1)
    times = np.linspace(0.0, T, number_of_steps + 1, dtype=np.float64)
    time_channel = np.broadcast_to(times, x.shape)
    features = np.stack((time_channel, x, running_integral), axis=-1)
    targets = exact_solution(x, running_integral)
    return features, targets


def make_data(
    number_of_steps: int,
    split_sizes: tuple[int, int, int],
    seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train_size, validation_size, test_size = split_sizes
    return {
        "train": simulate_split(train_size, number_of_steps, rng),
        "validation": simulate_split(validation_size, number_of_steps, rng),
        "test": simulate_split(test_size, number_of_steps, rng),
    }


def positive_integer(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def nonnegative_integer(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return value


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated subset of PDGM,Sig-LSTM,NRDE,SON-PPDE, or 'all'.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device (auto, cpu, cuda, cuda:0, or mps).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--data-seed",
        type=int,
        default=0,
        help="Seed for the fixed train/validation/test split (paper: 0).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small two-epoch smoke test instead of the paper-sized protocol.",
    )
    parser.add_argument(
        "--epochs",
        type=positive_integer,
        default=None,
        help="Override all epoch budgets.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Use one learning rate for every method (fair-budget studies).",
    )
    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
        help="Run the full epoch budget for every method.",
    )
    parser.add_argument(
        "--eval-branches",
        type=positive_integer,
        default=None,
        help="Override SON-PPDE evaluation samples (paper: 64).",
    )
    parser.add_argument("--steps", type=positive_integer, default=None)
    parser.add_argument("--train-size", type=positive_integer, default=None)
    parser.add_argument("--validation-size", type=positive_integer, default=None)
    parser.add_argument("--test-size", type=positive_integer, default=None)
    parser.add_argument("--batch-size", type=positive_integer, default=64)
    parser.add_argument("--latent-dim", type=positive_integer, default=32)
    parser.add_argument("--hidden-width", type=positive_integer, default=64)
    parser.add_argument("--num-workers", type=nonnegative_integer, default=0)
    parser.add_argument("--branch-chunk-size", type=positive_integer, default=8)
    parser.add_argument(
        "--branch-activation",
        choices=("elu", "silu", "tanh"),
        default="elu",
        help="Activation in SON-PPDE encoder/branch maps.",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_false",
        dest="save_checkpoints",
        help="Do not save reusable model checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "ren_tan",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_argument_parser().parse_args(argv)
    if args.quick:
        default_steps = 8
        default_split_sizes = (128, 64, 64)
        baseline_epochs = son_epochs = 2
        patience = 2
        k_evaluation = 4
    else:
        default_steps = 40
        default_split_sizes = (2048, 512, 1024)
        baseline_epochs, son_epochs = 60, 80
        patience = 10
        k_evaluation = 64
    number_of_steps = args.steps or default_steps
    split_sizes = (
        args.train_size or default_split_sizes[0],
        args.validation_size or default_split_sizes[1],
        args.test_size or default_split_sizes[2],
    )
    if args.epochs is not None:
        baseline_epochs = son_epochs = args.epochs
    if args.eval_branches is not None:
        k_evaluation = args.eval_branches
    baseline_lr = son_lr = args.learning_rate if args.learning_rate is not None else None

    config = TrainingConfig(
        latent_dim=args.latent_dim,
        hidden_width=args.hidden_width,
        batch_size=args.batch_size,
        baseline_epochs=baseline_epochs,
        son_epochs=son_epochs,
        patience=patience,
        baseline_lr=baseline_lr if baseline_lr is not None else 1.0e-3,
        son_lr=son_lr if son_lr is not None else 2.0e-3,
        branch_tau=0.2,
        branch_noise_dim=4,
        branch_steps=2,
        k_train=1,
        k_validation=4,
        k_evaluation=k_evaluation,
        branch_chunk_size=args.branch_chunk_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        save_checkpoints=args.save_checkpoints,
        branch_activation=args.branch_activation,
        early_stopping=not args.disable_early_stopping,
    )
    data = make_data(number_of_steps, split_sizes, args.data_seed)
    metadata = {
        "equation": "-D_t u-min_mu(mu*D_omega u)-max_a(a/2*D_omega^2 u)=f",
        "exact_solution": "cos(X_t + integral_0^t X_s ds)",
        "mu_bounds": [MU_LOWER, MU_UPPER],
        "a_bounds": [A_LOWER, A_UPPER],
        "simulation_sde": "dX_t=sqrt(0.04)dW_t",
        "T": T,
        "number_of_steps": number_of_steps,
        "path_integral_rule": "composite trapezoidal",
        "split_sizes": {
            "train": split_sizes[0],
            "validation": split_sizes[1],
            "test": split_sizes[2],
        },
        "quick_mode": args.quick,
        "data_seed": args.data_seed,
        "training_seed": args.seed,
    }
    return run_benchmark(
        experiment_name="Ren-Tan manufactured-solution PPDE",
        raw_data=data,
        config=config,
        methods=parse_methods(args.methods),
        output_directory=args.output_dir,
        initial_reference=1.0,
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
