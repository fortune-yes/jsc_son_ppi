"""Shared neural architectures and training utilities for the two SON-PPDE examples.

The paper compares architecture-level implementations of PDGM, Sig-LSTM,
NRDE, and SON-PPDE under a common all-prefix regression objective.  This module
contains those common components; each experiment has its own data generator
and exact reference solution in a separate entry-point script.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


METHODS = ("PDGM", "Sig-LSTM", "NRDE", "SON-PPDE")
SON_ABLATION_VARIANTS = (
    "full",
    "deterministic_branch",
    "matched_deterministic_branch",
    "single_branch_inference",
    "pointwise_mlp_encoder",
)
SON_ABLATION_LABELS = {
    "full": "Full SON-PPDE",
    "deterministic_branch": "Deterministic branch",
    "matched_deterministic_branch": "Matched deterministic branch",
    "single_branch_inference": "Single-branch inference",
    "pointwise_mlp_encoder": "Pointwise MLP encoder",
}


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
    branch_chunk_size: int = 8
    num_workers: int = 0
    seed: int = 0
    device: str = "auto"
    deterministic: bool = True
    save_checkpoints: bool = True
    branch_activation: str = "elu"
    early_stopping: bool = True

    def __post_init__(self) -> None:
        positive_integers = {
            "latent_dim": self.latent_dim,
            "hidden_width": self.hidden_width,
            "batch_size": self.batch_size,
            "baseline_epochs": self.baseline_epochs,
            "son_epochs": self.son_epochs,
            "patience": self.patience,
            "branch_noise_dim": self.branch_noise_dim,
            "branch_steps": self.branch_steps,
            "k_train": self.k_train,
            "k_validation": self.k_validation,
            "k_evaluation": self.k_evaluation,
            "branch_chunk_size": self.branch_chunk_size,
        }
        for name, value in positive_integers.items():
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        positive_floats = {
            "baseline_lr": self.baseline_lr,
            "son_lr": self.son_lr,
            "grad_clip": self.grad_clip,
            "branch_tau": self.branch_tau,
        }
        for name, value in positive_floats.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be finite and non-negative")
        if self.branch_activation not in {"elu", "silu", "tanh"}:
            raise ValueError(
                "branch_activation must be one of 'elu', 'silu', or 'tanh'"
            )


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


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # These flags matter only on CUDA; keeping them here makes the behavior
    # explicit when a user selects --device cuda.
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if requested.startswith("mps") and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available.")
    return torch.device(requested)


@contextmanager
def temporary_torch_seed(seed: int, device: torch.device) -> Iterator[None]:
    """Use a fixed RNG stream without perturbing the surrounding training RNG."""

    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        yield


def validate_raw_data(
    raw_data: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Fail early on malformed or non-finite experiment arrays."""

    required = {"train", "validation", "test"}
    missing = required.difference(raw_data)
    if missing:
        raise ValueError(f"Missing data splits: {sorted(missing)}")
    reference_shape: tuple[int, int] | None = None
    for split in ("train", "validation", "test"):
        features, targets = raw_data[split]
        if features.ndim != 3 or targets.ndim != 2:
            raise ValueError(
                f"{split} must have feature shape (paths, times, channels) and "
                f"target shape (paths, times); got {features.shape} and {targets.shape}"
            )
        if (
            features.shape[:2] != targets.shape
            or features.shape[0] == 0
            or features.shape[1] == 0
            or features.shape[2] == 0
        ):
            raise ValueError(
                f"Incompatible or empty {split} arrays: {features.shape}, {targets.shape}"
            )
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError(f"{split} contains NaN or infinite values")
        current_shape = (features.shape[1], features.shape[2])
        if reference_shape is None:
            reference_shape = current_shape
        elif current_shape != reference_shape:
            raise ValueError(
                f"All splits must share time/channel dimensions; {split} has "
                f"{current_shape}, expected {reference_shape}"
            )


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

    if path.ndim != 3:
        raise ValueError(f"path must be a 3-D tensor, got shape {tuple(path.shape)}")
    batch, length, channels = path.shape
    if length < 1 or channels < 1:
        raise ValueError("path must contain at least one time point and one channel")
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


def _activation_class(name: str) -> type[nn.Module]:
    activations: dict[str, type[nn.Module]] = {
        "elu": nn.ELU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }
    try:
        return activations[name]
    except KeyError as exc:
        raise ValueError(f"Unknown activation {name!r}") from exc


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
        branch_chunk_size: int,
        *,
        encoder_kind: str = "gru",
        stochastic_branch: bool = True,
        frozen_noise_branch: bool = False,
        activation_name: str = "elu",
    ) -> None:
        super().__init__()
        if branch_steps < 1:
            raise ValueError("branch_steps must be positive")
        if branch_chunk_size < 1:
            raise ValueError("branch_chunk_size must be positive")
        if stochastic_branch and frozen_noise_branch:
            raise ValueError(
                "A branch cannot be stochastic and frozen-noise at the same time"
            )
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.branch_tau = branch_tau
        self.branch_steps = branch_steps
        self.branch_chunk_size = branch_chunk_size
        if encoder_kind not in {"gru", "pointwise_mlp"}:
            raise ValueError(f"Unknown SON-PPDE encoder kind {encoder_kind!r}")
        self.encoder_kind = encoder_kind
        self.stochastic_branch = stochastic_branch
        self.frozen_noise_branch = frozen_noise_branch
        activation = _activation_class(activation_name)

        if encoder_kind == "gru":
            self.gru: nn.GRU | None = nn.GRU(
                input_dim, latent_dim, batch_first=True
            )
            self.pointwise_encoder: nn.Sequential | None = None
        else:
            self.gru = None
            self.pointwise_encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_width),
                activation(),
                nn.Linear(hidden_width, latent_dim),
            )
        self.projection = nn.Linear(latent_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.initial = nn.Linear(latent_dim, latent_dim)
        self.drift = _three_layer_network(
            latent_dim, hidden_width, latent_dim, activation
        )
        self.diffusion: nn.Sequential | None
        if stochastic_branch or frozen_noise_branch:
            self.diffusion = _three_layer_network(
                latent_dim, hidden_width, latent_dim * noise_dim, activation
            )
        else:
            self.diffusion = None
        self.branch_readout = nn.Linear(latent_dim, latent_dim)
        self.trunk = _three_layer_network(1, hidden_width, latent_dim, nn.SiLU)

        # The matched deterministic control keeps every diffusion-network
        # parameter active but contracts it against a fixed, normalized
        # Rademacher path instead of sampling auxiliary Wiener increments.
        frozen = torch.ones(branch_steps, noise_dim)
        frozen[:, 1::2] = -1.0
        frozen[1::2] *= -1.0
        frozen /= math.sqrt(noise_dim)
        # It is derived entirely from dimensions, so excluding it from the
        # state dict preserves compatibility with the archived checkpoints.
        self.register_buffer("frozen_noise", frozen, persistent=False)

    def _one_branch_path(
        self, initial: Tensor, standard_normals: Tensor | None = None
    ) -> Tensor:
        state = initial
        step_size = self.branch_tau / self.branch_steps
        noise_scale = math.sqrt(step_size)
        if standard_normals is not None and standard_normals.shape != (
            self.branch_steps,
            initial.shape[0],
            self.noise_dim,
        ):
            raise ValueError(
                "standard_normals must have shape "
                f"({self.branch_steps}, {initial.shape[0]}, {self.noise_dim})"
            )
        for step in range(self.branch_steps):
            drift = self.drift(state)
            if self.diffusion is not None:
                diffusion = self.diffusion(state).view(
                    state.shape[0], self.latent_dim, self.noise_dim
                )
                if standard_normals is not None:
                    noise = standard_normals[step]
                elif self.frozen_noise_branch:
                    noise = self.frozen_noise[step].expand(state.shape[0], -1)
                else:
                    noise = torch.randn(
                        state.shape[0],
                        self.noise_dim,
                        device=state.device,
                        dtype=state.dtype,
                    )
                noise = noise.to(device=state.device, dtype=state.dtype) * noise_scale
                stochastic_increment = torch.bmm(
                    diffusion, noise.unsqueeze(-1)
                ).squeeze(-1)
                state = state + drift * step_size + stochastic_increment
            else:
                state = state + drift * step_size
        return self.branch_readout(state)

    def forward(
        self,
        path: Tensor,
        branch_samples: int = 1,
        *,
        branch_noise: Tensor | None = None,
    ) -> Tensor:
        if branch_samples < 1:
            raise ValueError("branch_samples must be positive")
        if branch_noise is not None:
            expected = (
                branch_samples,
                self.branch_steps,
                path.shape[0],
                path.shape[1],
                self.noise_dim,
            )
            if tuple(branch_noise.shape) != expected:
                raise ValueError(
                    f"branch_noise must have shape {expected}, got "
                    f"{tuple(branch_noise.shape)}"
                )
            if not self.stochastic_branch:
                raise ValueError("branch_noise is only valid for a stochastic branch")
        if self.gru is not None:
            encoded, _ = self.gru(path)
        else:
            if self.pointwise_encoder is None:
                raise RuntimeError("Pointwise encoder is not initialized")
            encoded = self.pointwise_encoder(path)
        encoded = self.norm(self.projection(encoded))
        batch, length, _ = encoded.shape
        initial = torch.tanh(self.initial(encoded.reshape(batch * length, -1)))
        # The trunk query is the endpoint channel of the same stopped path.
        # Channel 1 is X_t in Experiment 1 and S_t in Experiment 2.
        trunk = self.trunk(path[:, :, 1:2].reshape(batch * length, 1))

        total = initial.new_zeros(batch * length)
        # Evaluate a few Monte Carlo branches at once.  This greatly reduces
        # Python/module-call overhead while keeping peak memory bounded.
        remaining = branch_samples
        offset = 0
        while remaining:
            chunk = min(remaining, self.branch_chunk_size)
            repeated_initial = (
                initial.unsqueeze(0)
                .expand(chunk, -1, -1)
                .reshape(chunk * batch * length, self.latent_dim)
            )
            chunk_noise = None
            if branch_noise is not None:
                chunk_noise = (
                    branch_noise[offset : offset + chunk]
                    .permute(1, 0, 2, 3, 4)
                    .reshape(
                        self.branch_steps,
                        chunk * batch * length,
                        self.noise_dim,
                    )
                )
            branches = self._one_branch_path(
                repeated_initial, standard_normals=chunk_noise
            ).view(
                chunk, batch * length, self.latent_dim
            )
            total = total + torch.einsum("knd,nd->n", branches, trunk)
            remaining -= chunk
            offset += chunk
        return (total / branch_samples).view(batch, length)


def build_son_ablation_model(
    variant: str,
    input_dim: int,
    config: TrainingConfig,
) -> SONPPDE:
    """Build a controlled SON-PPDE ablation while preserving shared settings."""

    if variant not in SON_ABLATION_VARIANTS:
        raise ValueError(
            f"Unknown ablation variant {variant!r}; choose from {SON_ABLATION_VARIANTS}"
        )
    encoder_kind = "pointwise_mlp" if variant == "pointwise_mlp_encoder" else "gru"
    stochastic_branch = variant not in {
        "deterministic_branch",
        "matched_deterministic_branch",
    }
    frozen_noise_branch = variant == "matched_deterministic_branch"
    return SONPPDE(
        input_dim,
        config.latent_dim,
        config.hidden_width,
        config.branch_noise_dim,
        config.branch_tau,
        config.branch_steps,
        config.branch_chunk_size,
        encoder_kind=encoder_kind,
        stochastic_branch=stochastic_branch,
        frozen_noise_branch=frozen_noise_branch,
        activation_name=config.branch_activation,
    )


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
            config.branch_chunk_size,
            activation_name=config.branch_activation,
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
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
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
    validation_samples = (
        config.k_validation
        if is_son and getattr(model, "stochastic_branch", True)
        else 1
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    model.to(device)
    best_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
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
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{name} produced a non-finite loss at epoch {epoch}"
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            total_squared_error += loss.item() * targets.numel()
            total_values += targets.numel()

        train_loss = total_squared_error / total_values
        # Reuse the same validation noise every epoch for SON-PPDE.  Otherwise
        # Monte Carlo noise can trigger arbitrary early stopping decisions.
        with temporary_torch_seed(config.seed + 10_000, device):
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
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if config.early_stopping and epochs_without_improvement >= config.patience:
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
    *,
    seed: int | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    model.eval()
    dummy = np.zeros(x.shape[:2], dtype=np.float32)
    loader = _make_loader(
        x,
        dummy,
        batch_size,
        False,
        0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions: list[np.ndarray] = []
    seed_context = temporary_torch_seed(seed, device) if seed is not None else nullcontext()
    with seed_context:
        for features, _ in loader:
            values = model(
                features.to(device, non_blocking=True),
                branch_samples=branch_samples,
            )
            predictions.append(values.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def prediction_metrics(
    predictions: np.ndarray,
    references: np.ndarray,
    initial_reference: float,
) -> dict[str, float]:
    if predictions.shape != references.shape or predictions.ndim != 2:
        raise ValueError(
            "predictions and references must be equally shaped 2-D arrays; "
            f"got {predictions.shape} and {references.shape}"
        )
    if not np.isfinite(predictions).all() or not np.isfinite(references).all():
        raise ValueError("predictions and references must be finite")
    error = predictions - references
    initial_prediction = float(predictions[:, 0].mean())
    return {
        "all_prefix_mae": float(np.mean(np.abs(error))),
        "all_prefix_rmse": float(np.sqrt(np.mean(error**2))),
        "terminal_mae": float(np.mean(np.abs(error[:, -1]))),
        "terminal_rmse": float(np.sqrt(np.mean(error[:, -1] ** 2))),
        "maximum_absolute_error": float(np.max(np.abs(error))),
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


def _method_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _cpu_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def load_model_checkpoint(
    checkpoint_path: Path | str,
    device: str = "auto",
) -> tuple[nn.Module, Standardization, dict[str, Any]]:
    """Reconstruct a trained model and its input/output scaling metadata."""

    resolved_device = resolve_device(device)
    payload = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=True,
    )
    config_values = dict(payload["training_config"])
    config_values["device"] = str(resolved_device)
    config = TrainingConfig(**config_values)
    if payload["method"] == "SON-PPDE" and payload.get("ablation_variant"):
        model = build_son_ablation_model(
            payload["ablation_variant"], payload["input_dim"], config
        )
    else:
        model = build_model(payload["method"], payload["input_dim"], config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device).eval()
    saved_stats = payload["standardization"]
    stats = Standardization(
        feature_mean=np.asarray(saved_stats["feature_mean"], dtype=np.float64).reshape(
            1, 1, -1
        ),
        feature_std=np.asarray(saved_stats["feature_std"], dtype=np.float64).reshape(
            1, 1, -1
        ),
        target_mean=float(saved_stats["target_mean"]),
        target_std=float(saved_stats["target_std"]),
    )
    return model, stats, payload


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
    validate_raw_data(raw_data)
    output_directory.mkdir(parents=True, exist_ok=True)
    methods = list(methods)
    if not methods:
        raise ValueError("At least one method must be selected")
    unknown_methods = set(methods).difference(METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown methods: {sorted(unknown_methods)}")
    set_seed(config.seed, config.deterministic)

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
        "resolved_device": str(device),
        "standardization": stats.to_jsonable(),
        "metadata": metadata,
        "results": {},
    }
    all_histories: list[dict[str, Any]] = []

    for name in methods:
        # Resetting every architecture to the documented seed makes a separate
        # --methods run reproduce that architecture's full-benchmark run.
        set_seed(config.seed, config.deterministic)
        model = build_model(name, train_x.shape[-1], config)
        train_loader = _make_loader(
            train_x,
            train_y,
            config.batch_size,
            True,
            config.seed,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
        )
        validation_loader = _make_loader(
            validation_x,
            validation_y,
            config.batch_size,
            False,
            config.seed,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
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
            seed=config.seed + 20_000,
            num_workers=config.num_workers,
        )
        predictions = prediction_scaled * stats.target_std + stats.target_mean
        metrics = prediction_metrics(predictions, test_references, initial_reference)
        metrics.update(
            {
                "parameters": count_parameters(model),
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "training_seconds": elapsed,
                "best_validation_mse": history[best_epoch - 1]["validation_mse"],
            }
        )
        slug = _method_slug(name)
        prediction_directory = output_directory / "predictions"
        prediction_directory.mkdir(exist_ok=True)
        prediction_path = prediction_directory / f"{slug}.npz"
        np.savez_compressed(
            prediction_path,
            predictions=predictions,
            references=test_references,
        )
        metrics["predictions_file"] = str(
            prediction_path.relative_to(output_directory).as_posix()
        )
        if config.save_checkpoints:
            checkpoint_directory = output_directory / "checkpoints"
            checkpoint_directory.mkdir(exist_ok=True)
            checkpoint_path = checkpoint_directory / f"{slug}.pt"
            torch.save(
                {
                    "format_version": 1,
                    "experiment": experiment_name,
                    "method": name,
                    "input_dim": train_x.shape[-1],
                    "model_state_dict": _cpu_state_dict(model),
                    "training_config": asdict(config),
                    "standardization": stats.to_jsonable(),
                    "metadata": metadata,
                    "metrics": metrics,
                },
                checkpoint_path,
            )
            metrics["checkpoint_file"] = str(
                checkpoint_path.relative_to(output_directory).as_posix()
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


def run_son_ablation(
    *,
    experiment_name: str,
    raw_data: dict[str, tuple[np.ndarray, np.ndarray]],
    config: TrainingConfig,
    output_directory: Path,
    initial_reference: float,
    metadata: dict[str, Any],
    full_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Run the four controlled SON-PPDE variants used by the paper.

    ``single_branch_inference`` shares the trained full-model weights and only
    changes the number of evaluation branches from ``k_evaluation`` to one.
    The deterministic-branch and pointwise-encoder variants are retrained from
    the documented seed under the same SON optimization protocol.
    """

    validate_raw_data(raw_data)
    output_directory.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed, config.deterministic)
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
        "study": "SON-PPDE component ablation",
        "training_config": asdict(config),
        "resolved_device": str(device),
        "standardization": stats.to_jsonable(),
        "metadata": metadata,
        "variant_definitions": {
            "full": "GRU encoder, stochastic neural-SDE branch, Monte Carlo mean",
            "deterministic_branch": "Diffusion term removed; drift branch retained",
            "matched_deterministic_branch": (
                "Same trainable parameter count as the full branch, with the "
                "diffusion map contracted against a fixed Rademacher path"
            ),
            "single_branch_inference": (
                "Full-model checkpoint evaluated with one branch sample"
            ),
            "pointwise_mlp_encoder": (
                "GRU replaced by a time-distributed MLP on the current prefix state"
            ),
        },
        "results": {},
    }
    all_histories: list[dict[str, Any]] = []

    def loaders() -> tuple[DataLoader, DataLoader]:
        return (
            _make_loader(
                train_x,
                train_y,
                config.batch_size,
                True,
                config.seed,
                num_workers=config.num_workers,
                pin_memory=device.type == "cuda",
            ),
            _make_loader(
                validation_x,
                validation_y,
                config.batch_size,
                False,
                config.seed,
                num_workers=config.num_workers,
                pin_memory=device.type == "cuda",
            ),
        )

    def evaluate(
        model: nn.Module,
        branch_samples: int,
        *,
        best_epoch: int,
        epochs_run: int,
        training_seconds: float,
        best_validation_mse: float,
    ) -> tuple[dict[str, Any], np.ndarray]:
        started = time.perf_counter()
        prediction_scaled = predict(
            model,
            test_x,
            config.batch_size,
            device,
            branch_samples,
            seed=config.seed + 20_000,
            num_workers=config.num_workers,
        )
        evaluation_seconds = time.perf_counter() - started
        predictions = prediction_scaled * stats.target_std + stats.target_mean
        metrics: dict[str, Any] = prediction_metrics(
            predictions, test_references, initial_reference
        )
        metrics.update(
            {
                "parameters": count_parameters(model),
                "best_epoch": best_epoch,
                "epochs_run": epochs_run,
                "training_seconds": training_seconds,
                "best_validation_mse": best_validation_mse,
                "evaluation_branches": branch_samples,
                "evaluation_seconds": evaluation_seconds,
            }
        )
        return metrics, predictions

    def save_variant(
        variant: str,
        model: nn.Module,
        metrics: dict[str, Any],
        predictions: np.ndarray,
        *,
        checkpoint: bool,
    ) -> None:
        slug = _method_slug(SON_ABLATION_LABELS[variant])
        prediction_directory = output_directory / "predictions"
        prediction_directory.mkdir(exist_ok=True)
        prediction_path = prediction_directory / f"{slug}.npz"
        np.savez_compressed(
            prediction_path,
            predictions=predictions,
            references=test_references,
        )
        metrics["predictions_file"] = str(
            prediction_path.relative_to(output_directory).as_posix()
        )
        if checkpoint and config.save_checkpoints:
            checkpoint_directory = output_directory / "checkpoints"
            checkpoint_directory.mkdir(exist_ok=True)
            checkpoint_path = checkpoint_directory / f"{slug}.pt"
            torch.save(
                {
                    "format_version": 1,
                    "experiment": experiment_name,
                    "method": "SON-PPDE",
                    "ablation_variant": variant,
                    "input_dim": train_x.shape[-1],
                    "model_state_dict": _cpu_state_dict(model),
                    "training_config": asdict(config),
                    "standardization": stats.to_jsonable(),
                    "metadata": metadata,
                    "metrics": metrics,
                },
                checkpoint_path,
            )
            metrics["checkpoint_file"] = str(
                checkpoint_path.relative_to(output_directory).as_posix()
            )
        summary["results"][SON_ABLATION_LABELS[variant]] = metrics

    if full_checkpoint is not None:
        full_model, checkpoint_stats, payload = load_model_checkpoint(
            full_checkpoint, str(device)
        )
        if payload["method"] != "SON-PPDE" or payload.get("ablation_variant"):
            raise ValueError("full_checkpoint must contain the unablated SON-PPDE")
        np.testing.assert_allclose(
            checkpoint_stats.feature_mean, stats.feature_mean, rtol=0.0, atol=1.0e-12
        )
        np.testing.assert_allclose(
            checkpoint_stats.feature_std, stats.feature_std, rtol=0.0, atol=1.0e-12
        )
        if not math.isclose(checkpoint_stats.target_mean, stats.target_mean, abs_tol=1e-12):
            raise ValueError("Checkpoint target mean does not match the regenerated data")
        if not math.isclose(checkpoint_stats.target_std, stats.target_std, abs_tol=1e-12):
            raise ValueError("Checkpoint target scale does not match the regenerated data")
        saved_metrics = payload["metrics"]
        full_training = {
            "best_epoch": int(saved_metrics["best_epoch"]),
            "epochs_run": int(saved_metrics["epochs_run"]),
            "training_seconds": float(saved_metrics["training_seconds"]),
            "best_validation_mse": float(saved_metrics["best_validation_mse"]),
        }
        full_source = str(full_checkpoint)
    else:
        set_seed(config.seed, config.deterministic)
        full_model = build_son_ablation_model("full", train_x.shape[-1], config)
        train_loader, validation_loader = loaders()
        history, best_epoch, elapsed = train_one_method(
            "SON-PPDE", full_model, train_loader, validation_loader, config, device
        )
        full_training = {
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "training_seconds": elapsed,
            "best_validation_mse": history[best_epoch - 1]["validation_mse"],
        }
        all_histories.extend(
            {"variant": SON_ABLATION_LABELS["full"], **row} for row in history
        )
        full_source = "trained within ablation run"

    full_metrics, full_predictions = evaluate(
        full_model,
        config.k_evaluation,
        **full_training,
    )
    full_metrics["training_source"] = full_source
    save_variant(
        "full", full_model, full_metrics, full_predictions, checkpoint=True
    )

    single_metrics, single_predictions = evaluate(
        full_model,
        1,
        **full_training,
    )
    single_metrics["training_source"] = "shares Full SON-PPDE checkpoint"
    single_metrics["shared_full_weights"] = True
    save_variant(
        "single_branch_inference",
        full_model,
        single_metrics,
        single_predictions,
        checkpoint=False,
    )

    for variant in (
        "deterministic_branch",
        "matched_deterministic_branch",
        "pointwise_mlp_encoder",
    ):
        set_seed(config.seed, config.deterministic)
        model = build_son_ablation_model(variant, train_x.shape[-1], config)
        train_loader, validation_loader = loaders()
        history, best_epoch, elapsed = train_one_method(
            "SON-PPDE", model, train_loader, validation_loader, config, device
        )
        evaluation_branches = (
            1
            if variant in {"deterministic_branch", "matched_deterministic_branch"}
            else config.k_evaluation
        )
        metrics, predictions = evaluate(
            model,
            evaluation_branches,
            best_epoch=best_epoch,
            epochs_run=len(history),
            training_seconds=elapsed,
            best_validation_mse=history[best_epoch - 1]["validation_mse"],
        )
        metrics["training_source"] = "trained within ablation run"
        save_variant(variant, model, metrics, predictions, checkpoint=True)
        all_histories.extend(
            {"variant": SON_ABLATION_LABELS[variant], **row} for row in history
        )

    full_rmse = summary["results"][SON_ABLATION_LABELS["full"]]["all_prefix_rmse"]
    for metrics in summary["results"].values():
        metrics["rmse_change_vs_full_percent"] = 100.0 * (
            metrics["all_prefix_rmse"] / full_rmse - 1.0
        )

    with (output_directory / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    with (output_directory / "history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "variant",
                "epoch",
                "train_mse",
                "validation_mse",
                "learning_rate",
            ),
        )
        writer.writeheader()
        writer.writerows(all_histories)

    for label, metrics in summary["results"].items():
        print(
            f"{label:25s} | RMSE={metrics['all_prefix_rmse']:.6e} "
            f"delta={metrics['rmse_change_vs_full_percent']:+.1f}% "
            f"params={metrics['parameters']:,}"
        )
    return summary
