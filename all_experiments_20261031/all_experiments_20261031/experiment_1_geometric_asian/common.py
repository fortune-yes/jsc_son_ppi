"""Shared neural architectures and training utilities for the two SON-PPDE examples.

The paper compares architecture-level implementations of PDGM, Sig-LSTM,
NRDE, and SON-PPDE under a common all-prefix regression objective.  This module
contains those common components; each experiment has its own data generator
and exact reference solution in a separate entry-point script.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


METHODS = ("PDGM", "Sig-LSTM", "NRDE", "SON-PPDE")


@dataclass
class TrainingConfig:
    latent_dim: int
    hidden_width: int
    batch_size: int = 64
    baseline_epochs: int = 60
    son_epochs: int = 80
    baseline_lr: float = 1.0e-3
    son_lr: float = 2.0e-3
    weight_decay: float = 1.0e-5
    grad_clip: float = 1.0
    patience: int = 10
    branch_tau: float = 0.2
    branch_noise_dim: int = 4
    branch_steps: int = 2
    k_train: int = 1
    k_validation: int = 4
    k_evaluation: int = 64
    seed: int = 0
    device: str = "cpu"


@dataclass
class Standardization:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "feature_mean": self.feature_mean.reshape(-1).tolist(),
            "feature_std": self.feature_std.reshape(-1).tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # These flags matter only on CUDA; keeping them here makes the behavior
    # explicit when a user selects --device cuda.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(requested)


def fit_standardization(train_x: np.ndarray, train_y: np.ndarray) -> Standardization:
    feature_mean = train_x.mean(axis=(0, 1), keepdims=True)
    feature_std = train_x.std(axis=(0, 1), keepdims=True)
    feature_std = np.where(feature_std < 1.0e-8, 1.0, feature_std)
    target_mean = float(train_y.mean())
    target_std = float(train_y.std())
    if target_std < 1.0e-8:
        target_std = 1.0
    return Standardization(feature_mean, feature_std, target_mean, target_std)


def standardize_data(
    x: np.ndarray, y: np.ndarray, stats: Standardization
) -> tuple[np.ndarray, np.ndarray]:
    x_scaled = (x - stats.feature_mean) / stats.feature_std
    y_scaled = (y - stats.target_mean) / stats.target_std
    return x_scaled.astype(np.float32), y_scaled.astype(np.float32)


def cumulative_signature_order_two(path: Tensor) -> Tensor:
    """Cumulative piecewise-linear signatures through level two.

    For a d-dimensional path the returned feature dimension is d + d^2.  The
    level-two Chen update is

        S2 <- S2 + S1 (x) dx + 0.5 dx (x) dx.

    This gives 12 features for the three-channel paths in the paper.
    """

    batch, length, channels = path.shape
    level_one = path.new_zeros(batch, channels)
    level_two = path.new_zeros(batch, channels, channels)
    outputs = [path.new_zeros(batch, channels + channels * channels)]
    increments = path[:, 1:] - path[:, :-1]
    for index in range(length - 1):
        dx = increments[:, index]
        level_two = (
            level_two
            + torch.einsum("bi,bj->bij", level_one, dx)
            + 0.5 * torch.einsum("bi,bj->bij", dx, dx)
        )
        level_one = level_one + dx
        outputs.append(torch.cat((level_one, level_two.flatten(1)), dim=-1))
    return torch.stack(outputs, dim=1)


class PDGM(nn.Module):
    """Unidirectional-GRU neural functional used in the controlled benchmark."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, latent_dim, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.readout = nn.Sequential(
            nn.Linear(latent_dim, hidden_width),
            nn.ELU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:
        del branch_samples
        hidden, _ = self.gru(path)
        return self.readout(self.norm(hidden)).squeeze(-1)


class SigLSTM(nn.Module):
    """Order-two cumulative-signature encoder followed by an LSTM."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:
        super().__init__()
        signature_dim = input_dim + input_dim * input_dim
        self.lstm = nn.LSTM(signature_dim, latent_dim, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.readout = nn.Sequential(
            nn.Linear(latent_dim, hidden_width),
            nn.ELU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:
        del branch_samples
        signature = cumulative_signature_order_two(path)
        hidden, _ = self.lstm(signature)
        return self.readout(self.norm(hidden)).squeeze(-1)


class NRDE(nn.Module):
    """Euler-discretized neural controlled differential equation.

    The vector field has one hidden layer, matching the 10,721-parameter NRDE
    reported for the paper's (m,n)=(32,64) Ren--Tan experiment.
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.initial = nn.Linear(input_dim, latent_dim)
        self.vector_field = nn.Sequential(
            nn.Linear(latent_dim, hidden_width),
            nn.ELU(),
            nn.Linear(hidden_width, latent_dim * input_dim),
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.readout = nn.Sequential(
            nn.Linear(latent_dim, hidden_width),
            nn.ELU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:
        del branch_samples
        hidden = torch.tanh(self.initial(path[:, 0]))
        states = [hidden]
        increments = path[:, 1:] - path[:, :-1]
        for index in range(increments.shape[1]):
            fields = self.vector_field(hidden).view(
                hidden.shape[0], self.latent_dim, self.input_dim
            )
            hidden = hidden + torch.einsum("bmd,bd->bm", fields, increments[:, index])
            states.append(hidden)
        all_states = torch.stack(states, dim=1)
        return self.readout(self.norm(all_states)).squeeze(-1)


def _three_layer_network(
    input_dim: int, hidden_width: int, output_dim: int, activation: type[nn.Module]
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_width),
        activation(),
        nn.Linear(hidden_width, hidden_width),
        activation(),
        nn.Linear(hidden_width, output_dim),
    )


class SONPPDE(nn.Module):
    """GRU--neural-SDE branch--trunk network described in the paper."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_width: int,
        noise_dim: int,
        branch_tau: float,
        branch_steps: int,
    ) -> None:
        super().__init__()
        if branch_steps < 1:
            raise ValueError("branch_steps must be positive")
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.branch_tau = branch_tau
        self.branch_steps = branch_steps

        self.gru = nn.GRU(input_dim, latent_dim, batch_first=True)
        self.projection = nn.Linear(latent_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.initial = nn.Linear(latent_dim, latent_dim)
        self.drift = _three_layer_network(latent_dim, hidden_width, latent_dim, nn.ELU)
        self.diffusion = _three_layer_network(
            latent_dim, hidden_width, latent_dim * noise_dim, nn.ELU
        )
        self.branch_readout = nn.Linear(latent_dim, latent_dim)
        self.trunk = _three_layer_network(1, hidden_width, latent_dim, nn.SiLU)

    def _one_branch_path(self, initial: Tensor) -> Tensor:
        state = initial
        step_size = self.branch_tau / self.branch_steps
        noise_scale = math.sqrt(step_size)
        for _ in range(self.branch_steps):
            drift = self.drift(state)
            diffusion = self.diffusion(state).view(
                state.shape[0], self.latent_dim, self.noise_dim
            )
            noise = torch.randn(
                state.shape[0], self.noise_dim, device=state.device, dtype=state.dtype
            ) * noise_scale
            stochastic_increment = torch.bmm(diffusion, noise.unsqueeze(-1)).squeeze(-1)
            state = state + drift * step_size + stochastic_increment
        return self.branch_readout(state)

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:
        if branch_samples < 1:
            raise ValueError("branch_samples must be positive")
        encoded, _ = self.gru(path)
        encoded = self.norm(self.projection(encoded))
        batch, length, _ = encoded.shape
        initial = torch.tanh(self.initial(encoded.reshape(batch * length, -1)))
        # The trunk query is the endpoint channel of the same stopped path.
        # Channel 1 is S_t in this Experiment 1. Ren-Tan is Experiment 2 in a separate engine.
        trunk = self.trunk(path[:, :, 1:2].reshape(batch * length, 1))

        total = initial.new_zeros(batch * length)
        # Sampling sequentially avoids allocating K copies of the m*q diffusion
        # tensor.  It makes K=64 evaluation safe on ordinary CPU machines.
        for _ in range(branch_samples):
            branch = self._one_branch_path(initial)
            total = total + torch.sum(branch * trunk, dim=-1)
        return (total / branch_samples).view(batch, length)


def build_model(name: str, input_dim: int, config: TrainingConfig) -> nn.Module:
    if name == "PDGM":
        return PDGM(input_dim, config.latent_dim, config.hidden_width)
    if name == "Sig-LSTM":
        return SigLSTM(input_dim, config.latent_dim, config.hidden_width)
    if name == "NRDE":
        return NRDE(input_dim, config.latent_dim, config.hidden_width)
    if name == "SON-PPDE":
        return SONPPDE(
            input_dim,
            config.latent_dim,
            config.hidden_width,
            config.branch_noise_dim,
            config.branch_tau,
            config.branch_steps,
        )
    raise ValueError(f"Unknown method {name!r}; choose from {METHODS}.")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
    )


@torch.no_grad()
def mean_squared_error(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    branch_samples: int,
) -> float:
    model.eval()
    squared_error = 0.0
    count = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        predictions = model(features, branch_samples=branch_samples)
        squared_error += torch.sum((predictions - targets) ** 2).item()
        count += targets.numel()
    return squared_error / count


def train_one_method(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
) -> tuple[list[dict[str, float]], int, float]:
    is_son = name == "SON-PPDE"
    max_epochs = config.son_epochs if is_son else config.baseline_epochs
    learning_rate = config.son_lr if is_son else config.baseline_lr
    validation_samples = config.k_validation if is_son else 1

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    model.to(device)
    best_state = copy.deepcopy(model.state_dict())
    best_validation = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_squared_error = 0.0
        total_values = 0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(
                features, branch_samples=config.k_train if is_son else 1
            )
            loss = torch.mean((predictions - targets) ** 2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            total_squared_error += loss.item() * targets.numel()
            total_values += targets.numel()

        train_loss = total_squared_error / total_values
        validation_loss = mean_squared_error(
            model, validation_loader, device, validation_samples
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_mse": train_loss,
                "validation_mse": validation_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        if validation_loss < best_validation:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= config.patience:
            break

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    return history, best_epoch, elapsed


@torch.no_grad()
def predict(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int,
    device: torch.device,
    branch_samples: int,
) -> np.ndarray:
    model.eval()
    dummy = np.zeros(x.shape[:2], dtype=np.float32)
    loader = _make_loader(x, dummy, batch_size, False, 0)
    predictions: list[np.ndarray] = []
    for features, _ in loader:
        values = model(features.to(device), branch_samples=branch_samples)
        predictions.append(values.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def prediction_metrics(
    predictions: np.ndarray,
    references: np.ndarray,
    initial_reference: float,
) -> dict[str, float]:
    error = predictions - references
    initial_prediction = float(predictions[:, 0].mean())
    return {
        "all_prefix_mae": float(np.mean(np.abs(error))),
        "all_prefix_rmse": float(np.sqrt(np.mean(error**2))),
        "terminal_mae": float(np.mean(np.abs(error[:, -1]))),
        "initial_prediction": initial_prediction,
        "initial_absolute_error": abs(initial_prediction - initial_reference),
        "initial_relative_error": abs(initial_prediction - initial_reference)
        / max(abs(initial_reference), 1.0e-15),
    }


def parse_methods(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(METHODS)
    aliases = {method.lower(): method for method in METHODS}
    selected: list[str] = []
    for item in raw.split(","):
        key = item.strip().lower()
        if key not in aliases:
            raise ValueError(f"Unknown method {item!r}; choose from {METHODS} or 'all'.")
        canonical = aliases[key]
        if canonical not in selected:
            selected.append(canonical)
    if not selected:
        raise ValueError("At least one method must be selected.")
    return selected


def run_benchmark(
    *,
    experiment_name: str,
    raw_data: dict[str, tuple[np.ndarray, np.ndarray]],
    config: TrainingConfig,
    methods: Iterable[str],
    output_directory: Path,
    initial_reference: float,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    methods = list(methods)
    set_seed(config.seed)

    stats = fit_standardization(*raw_data["train"])
    scaled_data = {
        split: standardize_data(features, targets, stats)
        for split, (features, targets) in raw_data.items()
    }
    train_x, train_y = scaled_data["train"]
    validation_x, validation_y = scaled_data["validation"]
    test_x, _ = scaled_data["test"]
    test_references = raw_data["test"][1]
    device = resolve_device(config.device)

    summary: dict[str, Any] = {
        "experiment": experiment_name,
        "training_config": asdict(config),
        "standardization": stats.to_jsonable(),
        "metadata": metadata,
        "results": {},
    }
    all_histories: list[dict[str, Any]] = []

    for name in methods:
        # Resetting every architecture to the documented seed makes a separate
        # --methods run reproduce that architecture's full-benchmark run.
        set_seed(config.seed)
        model = build_model(name, train_x.shape[-1], config)
        train_loader = _make_loader(
            train_x, train_y, config.batch_size, True, config.seed
        )
        validation_loader = _make_loader(
            validation_x, validation_y, config.batch_size, False, config.seed
        )
        history, best_epoch, elapsed = train_one_method(
            name, model, train_loader, validation_loader, config, device
        )
        evaluation_samples = config.k_evaluation if name == "SON-PPDE" else 1
        prediction_scaled = predict(
            model,
            test_x,
            config.batch_size,
            device,
            evaluation_samples,
        )
        predictions = prediction_scaled * stats.target_std + stats.target_mean
        metrics = prediction_metrics(predictions, test_references, initial_reference)
        metrics.update(
            {
                "parameters": count_parameters(model),
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "training_seconds": elapsed,
            }
        )
        summary["results"][name] = metrics
        for row in history:
            all_histories.append({"method": name, **row})

        print(
            f"{name:9s} | RMSE={metrics['all_prefix_rmse']:.6e} "
            f"MAE={metrics['all_prefix_mae']:.6e} "
            f"terminal={metrics['terminal_mae']:.6e} "
            f"params={metrics['parameters']:,} epoch={best_epoch}"
        )

    with (output_directory / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    with (output_directory / "history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "method",
                "epoch",
                "train_mse",
                "validation_mse",
                "learning_rate",
            ),
        )
        writer.writeheader()
        writer.writerows(all_histories)
    return summary
