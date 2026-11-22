"""Reproducible residual-only training and genuinely retrained ablations.

The neural SDE/GRU/trunk are inherited unchanged from the supplied common.py.
Branch calculations are evaluated only at queried nodes (algebraically the
same output), making finite-difference residual training much less expensive.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from common import (SONPPDE, TrainingConfig, build_son_ablation_model,
                    build_model, count_parameters, fit_standardization, set_seed)
from residual_operators import ren_tan_stencil_paths, asian_stencil_paths
from problems import (CASES, make_splits, terminal_values, reference_values,
                      residual_from_derivatives)
import ren_tan_robust_utility_common as robust

VARIANTS = ("full", "deterministic_branch", "matched_deterministic_branch",
            "pointwise_mlp_encoder", "PDGM", "Sig-LSTM", "NRDE")


@dataclass
class Config:
    case: str = "rt51"
    variant: str = "full"
    seed: int = 0
    data_seed: int = 20261002
    steps: int = 40
    train_size: int = 2048
    validation_size: int = 512
    test_size: int = 1024
    batch: int = 64
    updates: int = 5120
    validate_every: int = 128
    learning_rate: float = 0.001
    terminal_weight: float = 10.0
    epsilon: float = 0.01
    latent: int = 32
    width: int = 64
    noise_dim: int = 4
    branch_steps: int = 2
    k_train: int = 1
    k_validation: int = 4
    k_test: int = 64
    k_residual: int = 8
    activation: str = "silu"
    dtype: str = "float64"
    device: str = "cpu"
    threads: int = 1
    budget: str = "updates"
    seconds: float = 120.0
    validation_paths: int = 64
    residual_paths: int = 128
    reference_points: int = 121
    reference_steps: int = 800
    objective: str = "residual"
    stage: str = "paper"

    def validate(self):
        if self.case not in CASES or self.variant not in VARIANTS:
            raise ValueError("Unknown case or variant")
        for key in ("steps", "train_size", "validation_size", "test_size", "batch",
                    "updates", "validate_every", "latent", "width", "noise_dim",
                    "branch_steps", "k_train", "k_validation", "k_test", "k_residual",
                    "threads", "validation_paths", "residual_paths"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        for key in ("learning_rate", "terminal_weight", "epsilon", "seconds"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.budget not in ("updates", "walltime") or self.dtype not in ("float32", "float64"):
            raise ValueError("Invalid budget or dtype")
        if self.objective not in ("residual", "supervised"):
            raise ValueError("Invalid objective")


def fingerprint(config):
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()


def source_hash():
    h = hashlib.sha256()
    for name in ("solver.py", "problems.py", "common.py", "residual_operators.py",
                 "ren_tan_robust_utility_common.py", "geometric_asian_four_methods.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def make_model(c):
    tc = TrainingConfig(latent_dim=c.latent, hidden_width=c.width,
        branch_noise_dim=c.noise_dim, branch_steps=c.branch_steps,
        branch_activation=c.activation, seed=c.seed)
    model = (build_model(c.variant, 3, tc) if c.variant in ("PDGM", "Sig-LSTM", "NRDE")
             else build_son_ablation_model(c.variant, 3, tc))
    return model.to(device=c.device, dtype=getattr(torch, c.dtype))


def selected_values(model, scaled, rows, columns, k, generator=None, noise=None):
    """SON outputs at selected nodes; explicit noise shape (K,steps,Q,q)."""
    if not isinstance(model, SONPPDE):
        return model(scaled)[rows, columns]
    if model.gru is not None:
        encoded, _ = model.gru(scaled)
    else:
        encoded = model.pointwise_encoder(scaled)
    encoded = model.norm(model.projection(encoded[rows, columns]))
    initial = torch.tanh(model.initial(encoded))
    trunk = model.trunk(scaled[rows, columns, 1:2])
    q = len(rows)
    if not model.stochastic_branch:
        k = 1
    total = initial.new_zeros(q)
    for start in range(0, k, model.branch_chunk_size):
        n = min(model.branch_chunk_size, k - start)
        init = initial.unsqueeze(0).expand(n, -1, -1).reshape(n*q, -1)
        normals = None
        if model.stochastic_branch:
            normals = (noise[start:start+n] if noise is not None else torch.randn(
                n, model.branch_steps, q, model.noise_dim,
                dtype=scaled.dtype, device=scaled.device, generator=generator))
            normals = normals.permute(1, 0, 2, 3).reshape(model.branch_steps, n*q, model.noise_dim)
        branch = model._one_branch_path(init, normals).view(n, q, -1)
        total = total + (branch * trunk).sum(-1).sum(0)
    return total / k


class Evaluator:
    def __init__(self, model, c, stats):
        self.model, self.c = model, c
        opts = dict(device=c.device, dtype=getattr(torch, c.dtype))
        self.mean = torch.tensor(stats.feature_mean, **opts)
        self.std = torch.tensor(stats.feature_std, **opts)
        self.ym, self.ys = stats.target_mean, stats.target_std
        self.branch_queries = 0
        self.encoder_nodes = 0

    def tensor(self, value):
        return torch.as_tensor(value, device=self.c.device, dtype=getattr(torch, self.c.dtype))

    def values(self, paths, rows, columns, k, generator, noise=None):
        self.encoder_nodes += paths.shape[0] * paths.shape[1]
        effective_k = k if isinstance(self.model, SONPPDE) and self.model.stochastic_branch else 1
        self.branch_queries += len(rows) * effective_k if isinstance(self.model, SONPPDE) else 0
        return selected_values(self.model, (paths-self.mean)/self.std, rows, columns,
                               k, generator, noise) * self.ys + self.ym

    def paired_noise(self, batch, groups, k, generator):
        if not isinstance(self.model, SONPPDE) or not self.model.stochastic_branch:
            return None
        n = torch.randn(k, self.model.branch_steps, batch, self.model.noise_dim,
                        generator=generator, device=self.c.device, dtype=self.mean.dtype)
        return n.repeat(1, 1, groups, 1)

    def residual(self, prefix, k, generator):
        b, length, _ = prefix.shape
        h, eps = 1/self.c.steps, self.c.epsilon
        ar = torch.arange(b, device=prefix.device)
        if self.c.case == "rt53":
            # v(t,x,y) uses a singleton state with the SAME SON parameterization.
            # Partial t derivative fixes x,y. Partial y derivative is separate.
            state = prefix[:, -1:]
            points = [state.clone() for _ in range(6)]
            points[1][:, 0, 0] += h
            points[2][:, 0, 1] += eps
            points[3][:, 0, 1] -= eps
            points[4][:, 0, 2] += eps
            points[5][:, 0, 2] -= eps
            paths = torch.cat(points)
            rows = torch.arange(6*b, device=prefix.device)
            columns = torch.zeros_like(rows)
            v = self.values(paths, rows, columns, k, generator,
                            self.paired_noise(b, 6, k, generator)).view(6, b)
            current, flat, plus, minus, yp, ym = v
            dy = (yp-ym)/(2*eps)
        else:
            stencil = asian_stencil_paths if self.c.case == "asian" else ren_tan_stencil_paths
            flat, plus, minus = stencil(prefix, h, eps)
            paths = torch.cat((flat, plus, minus))
            rows = torch.cat((ar, ar, ar+b, ar+2*b))
            columns = torch.cat((torch.full_like(ar, length-1), torch.full_like(ar, length),
                                 torch.full_like(ar, length-1), torch.full_like(ar, length-1)))
            v = self.values(paths, rows, columns, k, generator,
                            self.paired_noise(b, 4, k, generator)).view(4, b)
            current, flat, plus, minus = v
            dy = None
        return residual_from_derivatives(self.c.case, prefix[:, -1], current,
                (flat-current)/h, (plus-minus)/(2*eps), (plus-2*current+minus)/eps**2, dy)

    def terminal(self, paths, k, generator):
        if self.c.case == "rt53":
            paths = paths[:, -1:]
        rows = torch.arange(len(paths), device=paths.device)
        cols = torch.full_like(rows, paths.shape[1]-1)
        return self.values(paths, rows, cols, k, generator)

    def all_values(self, paths, k, generator):
        b, length, _ = paths.shape
        if self.c.case == "rt53":
            paths = paths.reshape(b*length, 1, 3)
            rows = torch.arange(b*length, device=paths.device)
            cols = torch.zeros_like(rows)
        else:
            rows = torch.arange(b, device=paths.device).repeat_interleave(length)
            cols = torch.arange(length, device=paths.device).repeat(b)
        return self.values(paths, rows, cols, k, generator).view(b, length)


def rng(c, seed):
    return torch.Generator(device=c.device).manual_seed(seed)


def sync(c):
    if c.device.startswith("cuda"):
        torch.cuda.synchronize(c.device)


@torch.no_grad()
def validation(ev, paths, c):
    """All time indices on fixed validation paths; no interior solution labels."""
    ev.model.eval()
    gen = rng(c, c.data_seed+91001)
    paths = ev.tensor(paths[:c.validation_paths])
    residual = [ev.residual(paths[:, :j+1], c.k_validation, gen) for j in range(c.steps)]
    residual_mse = float(torch.cat(residual).square().mean())
    target = ev.tensor(terminal_values(c.case, paths.cpu().numpy()))
    terminal_mse = float((ev.terminal(paths, c.k_validation, gen)-target).square().mean())
    return residual_mse+c.terminal_weight*terminal_mse, residual_mse, terminal_mse


def reference_for(c, root):
    if c.case not in ("rt52", "rt53"):
        return None
    # Generation is delayed until after residual-only checkpoint selection.
    ref = robust.solve_reference(c.steps, spatial_points=c.reference_points,
                                internal_steps=c.reference_steps)
    ref.save(root / "reference.npz")
    return ref


@torch.no_grad()
def evaluate(ev, paths, c, reference):
    ev.model.eval()
    predictions = []
    gen = rng(c, c.data_seed+92001)
    sync(c)
    started = time.perf_counter()
    for offset in range(0, len(paths), c.batch):
        predictions.append(ev.all_values(ev.tensor(paths[offset:offset+c.batch]), c.k_test, gen).cpu().numpy())
    sync(c)
    prediction_seconds = time.perf_counter()-started
    predictions = np.concatenate(predictions)
    truth = reference_values(c.case, paths, reference)
    error = predictions-truth
    residuals = []
    gen = rng(c, c.data_seed+93001)
    n = min(c.residual_paths, len(paths))
    for j in range(c.steps):
        pieces = []
        for offset in range(0, n, c.batch):
            pieces.append(ev.residual(ev.tensor(paths[offset:min(offset+c.batch,n), :j+1]),
                                      c.k_residual, gen).cpu().numpy())
        residuals.append(np.concatenate(pieces))
    residuals = np.stack(residuals, axis=1)
    metrics = dict(all_prefix_rmse=float(np.sqrt(np.mean(error**2))),
        interior_rmse=float(np.sqrt(np.mean(error[:, :-1]**2))),
        terminal_rmse=float(np.sqrt(np.mean(error[:, -1]**2))),
        mae=float(np.mean(abs(error))), max_abs_error=float(np.max(abs(error))),
        relative_l2=float(np.linalg.norm(error)/max(np.linalg.norm(truth),1e-15)),
        initial_prediction=float(np.mean(predictions[:, 0])), initial_reference=float(truth[0, 0]),
        initial_abs_error=float(abs(np.mean(predictions[:, 0])-truth[0, 0])),
        residual_rmse=float(np.sqrt(np.mean(residuals**2))),
        residual_max_abs=float(np.max(abs(residuals))), prediction_seconds=prediction_seconds)
    return metrics, predictions, truth, residuals


def run(c: Config, output: Path, resume=True):
    c.validate()
    output = Path(output)
    key, code_sha = fingerprint(c), source_hash()
    result_path = output / "result.json"
    if resume and result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["config_sha256"] != key or result["source_sha256"] != code_sha:
            raise ValueError(f"Existing run has different config/source: {output}; choose a new directory")
        if not (output/"checkpoint.pt").exists() or not (output/"predictions.npz").exists():
            raise ValueError(f"Incomplete artifacts in {output}")
        return result
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c.threads)
    set_seed(c.seed)
    splits = make_splits(c.case, (c.train_size,c.validation_size,c.test_size), c.steps, c.data_seed)
    stats = fit_standardization(splits["train"], terminal_values(c.case,splits["train"])[:,None])
    model = make_model(c)
    ev = Evaluator(model, c, stats)
    train_paths = ev.tensor(splits["train"])
    terminal = ev.tensor(terminal_values(c.case,splits["train"]))
    # The ONLY branch that permits interior labels is explicitly supervised.
    reference = reference_for(c, output) if c.objective == "supervised" else None
    labels = ev.tensor(reference_values(c.case,splits["train"],reference)) if c.objective == "supervised" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.learning_rate, weight_decay=1e-5)
    data_rng = np.random.default_rng(c.seed+17001)
    gen = rng(c, c.seed+18001)
    best_value, best_step = math.inf, 0
    best_state = None
    history = []
    seen = 0
    sync(c)
    started = time.perf_counter()
    optimization_seconds = 0.0
    for update in range(1, c.updates+1):
        sync(c)
        elapsed = time.perf_counter()-started
        if c.budget == "walltime" and elapsed >= c.seconds and best_state is not None:
            break
        model.train()
        ids = data_rng.integers(0,c.train_size,size=c.batch)
        paths, target = train_paths[ids], terminal[ids]
        # Explicit cycle guarantees t=0 inclusion; paired across all methods.
        j = (update-1) % c.steps
        progress = (update-1)/c.updates if c.budget == "updates" else min(elapsed/c.seconds,1)
        lr = c.learning_rate * (0.1 + 0.9*0.5*(1+math.cos(math.pi*progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        opt_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if c.objective == "residual":
            r = ev.residual(paths[:, :j+1], c.k_train, gen)
            p = ev.terminal(paths, c.k_train, gen)
            loss = r.square().mean()+c.terminal_weight*(p-target).square().mean()
        else:
            prediction = ev.all_values(paths,c.k_train,gen)
            loss = ((prediction-labels[ids])/max(stats.target_std,1e-8)).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {update}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        sync(c)
        optimization_seconds += time.perf_counter()-opt_start
        seen = update
        if update % c.validate_every == 0 or update == c.updates or best_state is None:
            # Selector is residual+terminal even for optional supervised controls.
            val, rp, tp = validation(ev,splits["validation"],c)
            sync(c)
            history.append(dict(update=update, train_objective=float(loss.detach()),
                validation_objective=val, validation_residual_mse=rp,
                validation_terminal_mse=tp, learning_rate=lr,
                elapsed_seconds=time.perf_counter()-started))
            write_json(output/"history.json",history)
            if val < best_value:
                best_value,best_step = val,update
                best_state = {name:t.detach().cpu().clone() for name,t in model.state_dict().items()}
    sync(c)
    training_seconds = time.perf_counter()-started
    training_counts = dict(branch_endpoint_samples=ev.branch_queries, encoder_nodes=ev.encoder_nodes)
    model.load_state_dict(best_state)
    if reference is None:
        reference = reference_for(c,output)
    metrics,predictions,truth,residuals = evaluate(ev,splits["test"],c,reference)
    np.savez_compressed(output/"predictions.npz",predictions=predictions,references=truth,
        residuals=residuals, times=np.linspace(0,1,c.steps+1),
        path_rmse=np.sqrt(np.mean((predictions-truth)**2,axis=1)))
    # Saved terminal state permits analysis of checkpoint-selection effects.
    torch.save(dict(config=asdict(c),model_state_dict=best_state,
        standardization=stats.to_jsonable(),best_update=best_step,
        source_sha256=code_sha),output/"checkpoint.pt")
    metrics.update(parameters=count_parameters(model), updates=seen, best_update=best_step,
        best_validation_objective=best_value,training_seconds=training_seconds,
        optimization_seconds=optimization_seconds,**training_counts)
    data_hash = hashlib.sha256(splits["test"].tobytes()).hexdigest()
    result = dict(status="complete",config=asdict(c),config_sha256=key,source_sha256=code_sha,
        test_data_sha256=data_hash,metrics=metrics,normalization=stats.to_jsonable(),
        interior_labels_used=c.objective=="supervised",
        checkpoint_selector="validation residual + terminal (no test labels)",
        early_stopping=False,
        reference_kind="independent finite difference grid" if reference else "analytic",
        environment=dict(python=platform.python_version(),torch=torch.__version__,
            numpy=np.__version__,platform=platform.platform(),processor=platform.processor(),
            device=c.device,threads=c.threads),
        walltime_budget_overrun_seconds=max(0,training_seconds-c.seconds) if c.budget=="walltime" else 0)
    write_json(result_path,result)
    print(f"{c.case}/{c.variant}/s{c.seed}/{c.budget}: RMSE={metrics['all_prefix_rmse']:.4g} "
          f"residual={metrics['residual_rmse']:.4g}, updates={seen}, {training_seconds:.1f}s",flush=True)
    return result
