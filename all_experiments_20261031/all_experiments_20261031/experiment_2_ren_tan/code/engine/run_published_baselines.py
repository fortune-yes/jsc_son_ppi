"""Reproduce paper-based PDGM, Sig-LSTM, and NRDE experiment protocols.

Native PDGM: Galerkin PPDE residual, applicable to all four equations.
Native Sig-LSTM/NRDE: orthogonal projection and martingale/hedge losses,
applicable to the linear geometric-Asian pricing equation. Their use on
fully nonlinear Ren--Tan equations is explicitly named residual_adapted.

Run --help or read PUBLISHED_BASELINES_CN.md before interpreting results.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
import concurrent.futures
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import geometric_asian_four_methods as asian
from common import count_parameters, fit_standardization, set_seed
from problems import CASES, make_splits, sample_paths, terminal_values
from published_baselines import build_paper_model
from solver import Config as SolverConfig, Evaluator, evaluate, rng, validation
import ren_tan_robust_utility_common as robust


METHODS = ("pdgm", "siglstm", "nrde")
OBJECTIVES = ("galerkin", "residual_adapted", "orthogonal", "martingale")


@dataclass(frozen=True)
class Experiment:
    case: str
    method: str
    objective: str
    seed: int
    profile: str = "paper"
    data_seed: int = 20261002
    steps: int = 40
    train_size: int = 2048
    validation_size: int = 512
    test_size: int = 1024
    batch: int = 64
    updates: int = 5120
    budget: str = "updates"
    seconds: float = 120.0
    validate_every: int = 128
    validation_paths: int = 64
    residual_paths: int = 128
    epsilon: float = 0.01
    terminal_weight: float = 10.0
    native_terminal_weight: float = 1.0
    native_time_stride: int = 4
    learning_rate: float = 0.001
    hidden: int = 32
    width: int = 64
    signature_depth: int = 0  # 0 selects method default: 4 / 3
    segment_length: int = 4
    ode_steps: int = 2
    optimizer: str = "controlled"  # controlled AdamW or method-paper optimizer
    sampling: str = "fixed"  # fixed paired pool or fresh paths each update
    device: str = "cpu"
    dtype: str = "float64"
    threads: int = 1
    reference_points: int = 121
    reference_steps: int = 800

    def validate(self) -> None:
        if self.case not in CASES or self.method not in METHODS or self.objective not in OBJECTIVES:
            raise ValueError("unknown case, method, or objective")
        if self.method == "pdgm" and self.objective != "galerkin":
            raise ValueError("PDGM's native protocol is Galerkin")
        if self.method != "pdgm" and self.objective == "galerkin":
            raise ValueError("Galerkin is reserved for native PDGM")
        if self.objective in ("orthogonal", "martingale") and self.case != "asian":
            raise ValueError("native pricing objectives require the linear Asian problem")
        if self.optimizer not in ("controlled", "paper"):
            raise ValueError("optimizer must be controlled or paper")
        if self.sampling not in ("fixed", "fresh"):
            raise ValueError("sampling must be fixed or fresh")
        if self.budget not in ("updates", "walltime") or self.seconds <= 0:
            raise ValueError("budget must be updates or walltime, with positive seconds")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        for name in ("steps", "train_size", "validation_size", "test_size", "batch",
                     "updates", "validate_every", "validation_paths", "residual_paths",
                     "hidden", "width", "segment_length", "ode_steps", "threads",
                     "reference_points", "reference_steps", "native_time_stride"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.signature_depth < 0 or self.learning_rate <= 0 or self.epsilon <= 0:
            raise ValueError("invalid depth, learning rate, or epsilon")
        if self.reference_steps % self.steps:
            raise ValueError("reference_steps must be divisible by steps")

    def solver_config(self) -> SolverConfig:
        # Evaluator needs a known variant name but never instantiates that model.
        return SolverConfig(case=self.case, variant="PDGM", seed=self.seed,
            data_seed=self.data_seed, steps=self.steps, train_size=self.train_size,
            validation_size=self.validation_size, test_size=self.test_size,
            batch=self.batch, updates=self.updates, validate_every=self.validate_every,
            validation_paths=self.validation_paths, residual_paths=self.residual_paths,
            epsilon=self.epsilon, terminal_weight=self.terminal_weight,
            latent=self.hidden, width=self.width, learning_rate=self.learning_rate,
            k_train=1, k_validation=1, k_test=1, k_residual=1,
            dtype=self.dtype, device=self.device, threads=self.threads,
            reference_points=self.reference_points, reference_steps=self.reference_steps,
            objective="residual", stage="published_baselines")


def _source_hash() -> str:
    names = ("published_baselines.py", "run_published_baselines.py", "solver.py",
             "problems.py", "residual_operators.py", "ren_tan_robust_utility_common.py",
             "common.py", "geometric_asian_four_methods.py")
    h = hashlib.sha256()
    for name in names:
        h.update((Path(__file__).parent/name).read_bytes())
    return h.hexdigest()


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


class PaperEvaluator(Evaluator):
    def values(self, paths, rows, columns, k, generator, noise=None):
        self.encoder_nodes += paths.shape[0]*paths.shape[1]
        return self.model.forward_selected((paths-self.mean)/self.std,
                                            rows, columns)*self.ys+self.ym


def _make_optimizer(experiment: Experiment, parameters):
    if experiment.optimizer == "controlled":
        return torch.optim.AdamW(parameters, lr=experiment.learning_rate, weight_decay=1e-5)
    if experiment.method == "nrde":
        return torch.optim.Adagrad(parameters, lr=experiment.learning_rate)
    if experiment.method == "siglstm":
        return torch.optim.RMSprop(parameters, lr=experiment.learning_rate)
    return torch.optim.SGD(parameters, lr=experiment.learning_rate)


def _native_loss(ev: Evaluator, hedge: nn.Module | None, paths: Tensor,
                 payoff: Tensor, experiment: Experiment) -> Tensor:
    c = ev.c
    nodes = list(range(0, paths.shape[1], experiment.native_time_stride))
    if nodes[-1] != paths.shape[1]-1:
        nodes.append(paths.shape[1]-1)
    columns = torch.tensor(nodes, device=paths.device).repeat(len(paths))
    rows = torch.arange(len(paths), device=paths.device).repeat_interleave(len(nodes))
    prediction = ev.values(paths, rows, columns, 1, None).view(len(paths), -1)
    times = paths[:, nodes, 0]
    if experiment.objective == "orthogonal":
        future_value = torch.exp(-asian.R*(1-times))*payoff[:, None]
        return (prediction-future_value).square().mean()
    if experiment.objective != "martingale" or hedge is None:
        raise ValueError("martingale loss needs a hedge network")
    scaled = (paths-ev.mean)/ev.std
    hedge_value = hedge.forward_selected(scaled, rows, columns).view(len(paths), -1)*ev.ys
    discounted_price = prediction*torch.exp(-asian.R*times)
    discounted_asset = paths[:, nodes, 1]*torch.exp(-asian.R*times)
    increments = discounted_price[:, 1:]-discounted_price[:, :-1]
    hedge_increments = hedge_value[:, :-1]*(discounted_asset[:, 1:]-discounted_asset[:, :-1])
    return ((increments-hedge_increments).square().sum(dim=1) +
            experiment.native_terminal_weight*(prediction[:, -1]-payoff).square()).mean()


@torch.no_grad()
def _validation_loss(ev: Evaluator, hedge: nn.Module | None,
                     validation_paths: Tensor, experiment: Experiment) -> float:
    ev.model.eval()
    if hedge is not None:
        hedge.eval()
    c = ev.c
    subset = validation_paths[:experiment.validation_paths]
    if experiment.objective in ("galerkin", "residual_adapted"):
        return validation(ev, subset.cpu().numpy(), c)[0]
    payoff = torch.as_tensor(terminal_values(experiment.case, subset.cpu().numpy()),
                            device=subset.device, dtype=subset.dtype)
    return float(_native_loss(ev, hedge, subset, payoff, experiment))


def run_one(experiment: Experiment, output: Path) -> dict:
    experiment.validate()
    output = Path(output)
    config = asdict(experiment)
    source_hash = _source_hash()
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    result_path = output/"result.json"
    if result_path.exists():
        prior = json.loads(result_path.read_text(encoding="utf-8"))
        if prior["config_sha256"] != config_hash or prior["source_sha256"] != source_hash:
            raise ValueError(f"Existing result differs from source/config: {output}")
        if not (output/"checkpoint.pt").exists() or not (output/"predictions.npz").exists():
            raise ValueError(f"Incomplete cached result: {output}")
        return prior
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(experiment.threads)
    set_seed(experiment.seed)
    c = experiment.solver_config()
    splits = make_splits(experiment.case,
                         (experiment.train_size, experiment.validation_size,
                          experiment.test_size), experiment.steps, experiment.data_seed)
    stats = fit_standardization(splits["train"],
                                terminal_values(experiment.case, splits["train"])[:, None])
    model = build_paper_model(experiment.method, input_dim=3, hidden=experiment.hidden,
                              width=experiment.width,
                              depth=experiment.signature_depth or None,
                              segment_length=experiment.segment_length,
                              ode_steps=experiment.ode_steps).to(
                                  device=experiment.device,
                                  dtype=getattr(torch, experiment.dtype))
    hedge = None
    if experiment.objective == "martingale":
        hedge = build_paper_model(experiment.method, input_dim=3,
            hidden=experiment.hidden, width=experiment.width,
            depth=experiment.signature_depth or None,
            segment_length=experiment.segment_length,
            ode_steps=experiment.ode_steps).to(
                device=experiment.device, dtype=getattr(torch, experiment.dtype))
    ev = PaperEvaluator(model, c, stats)
    train_paths = ev.tensor(splits["train"])
    validation_paths = ev.tensor(splits["validation"])
    payoffs = ev.tensor(terminal_values(experiment.case, splits["train"]))
    parameters = list(model.parameters()) + (list(hedge.parameters()) if hedge else [])
    optimizer = _make_optimizer(experiment, parameters)
    data_rng = np.random.default_rng(experiment.seed+17001)
    branch_rng = rng(c, experiment.seed+18001)
    best = math.inf
    best_model = None
    best_hedge = None
    best_update = 0
    history = []
    seen = 0
    elapsed_before = 0.0
    resume_path = output/"training_state.pt"
    if resume_path.exists() and experiment.budget == "updates":
        state = torch.load(resume_path, map_location=experiment.device, weights_only=False)
        if state["source_sha256"] != source_hash or state["config_sha256"] != config_hash:
            raise ValueError(f"Resume state differs from source/config: {output}")
        model.load_state_dict(state["model"])
        if hedge is not None:
            hedge.load_state_dict(state["hedge"])
        optimizer.load_state_dict(state["optimizer"])
        data_rng.bit_generator.state = state["data_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        seen, history = state["seen"], state["history"]
        best, best_update = state["best"], state["best_update"]
        best_model, best_hedge = state["best_model"], state["best_hedge"]
        elapsed_before = state["elapsed"]
    start = time.perf_counter()
    for update in range(seen+1, experiment.updates+1):
        if (experiment.budget == "walltime" and time.perf_counter()-start >= experiment.seconds
                and best_model is not None):
            break
        model.train()
        if hedge is not None:
            hedge.train()
        if experiment.sampling == "fixed":
            indices = data_rng.integers(0, experiment.train_size, size=experiment.batch)
            paths = train_paths[indices]
            payoff = payoffs[indices]
        else:
            fresh = sample_paths(experiment.case, experiment.batch,
                                 experiment.steps, data_rng)
            paths = ev.tensor(fresh)
            payoff = ev.tensor(terminal_values(experiment.case, fresh))
        optimizer.zero_grad(set_to_none=True)
        if experiment.optimizer == "controlled":
            progress = ((update-1)/experiment.updates if experiment.budget == "updates"
                        else min((time.perf_counter()-start)/experiment.seconds, 1.0))
            for group in optimizer.param_groups:
                group["lr"] = experiment.learning_rate*(0.1+0.9*0.5*(1+math.cos(math.pi*progress)))
        if experiment.objective in ("galerkin", "residual_adapted"):
            j = (update-1) % experiment.steps
            residual = ev.residual(paths[:, :j+1], 1, branch_rng)
            endpoint = ev.terminal(paths, 1, branch_rng)
            loss = residual.square().mean() + experiment.terminal_weight*\
                (endpoint-payoff).square().mean()
        else:
            loss = _native_loss(ev, hedge, paths, payoff, experiment)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {update}")
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen = update
        if update % experiment.validate_every == 0 or update == experiment.updates or update == 1:
            score = _validation_loss(ev, hedge, validation_paths, experiment)
            if not math.isfinite(score):
                raise FloatingPointError(f"nonfinite validation objective at update {update}")
            history.append(dict(update=update, train_loss=float(loss.detach()),
                                validation_loss=score))
            if score < best:
                best, best_update = score, update
                best_model = copy.deepcopy(model.state_dict())
                best_hedge = copy.deepcopy(hedge.state_dict()) if hedge else None
            elapsed = elapsed_before+time.perf_counter()-start
            _write_json(output/"progress.json", dict(update=seen, total=experiment.updates,
                elapsed_seconds=elapsed, best_validation_loss=best,
                last_validation_loss=score, status="training"))
            _write_json(output/"history.json", history)
            if experiment.budget == "updates":
                temp_state = resume_path.with_suffix(".tmp")
                torch.save(dict(source_sha256=source_hash, config_sha256=config_hash,
                    model=model.state_dict(), hedge=hedge.state_dict() if hedge else None,
                    optimizer=optimizer.state_dict(), data_rng=data_rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), seen=seen, history=history,
                    best=best, best_update=best_update, best_model=best_model,
                    best_hedge=best_hedge, elapsed=elapsed), temp_state)
                temp_state.replace(resume_path)
    training_seconds = elapsed_before+time.perf_counter()-start
    model.load_state_dict(best_model)
    if hedge is not None:
        hedge.load_state_dict(best_hedge)
    reference = None
    if experiment.case in ("rt52", "rt53"):
        reference = robust.solve_reference(experiment.steps,
            spatial_points=experiment.reference_points,
            internal_steps=experiment.reference_steps)
        reference.save(output/"reference.npz")
    metrics, predictions, truth, residuals = evaluate(ev, splits["test"], c, reference)
    metrics.update(training_seconds=training_seconds, best_update=best_update,
                   validation_objective=best, updates=seen,
                   parameters=count_parameters(model)+(count_parameters(hedge) if hedge else 0))
    metrics["budget_overrun_seconds"] = (max(0.0, training_seconds-experiment.seconds)
                                          if experiment.budget == "walltime" else 0.0)
    if experiment.case == "asian":
        metrics.update(negative_prediction_fraction=float(np.mean(predictions < 0)),
                       minimum_prediction=float(predictions.min()))
    np.savez_compressed(output/"predictions.npz", predictions=predictions,
                        references=truth, residuals=residuals,
                        times=np.linspace(0, 1, experiment.steps+1))
    torch.save(dict(config=config, model=model.state_dict(),
                    hedge=hedge.state_dict() if hedge else None,
                    standardization=stats.to_jsonable(),
                    source_sha256=source_hash), output/"checkpoint.pt")
    _write_json(output/"history.json", history)
    result = dict(status="complete", config=config, config_sha256=config_hash,
                  source_sha256=source_hash, metrics=metrics,
                  test_data_sha256=hashlib.sha256(splits["test"].tobytes()).hexdigest(),
                  interior_reference_labels_used=False,
                  selector="fixed validation native loss" if experiment.objective in
                           ("orthogonal", "martingale") else "fixed validation residual + terminal",
                  original_algorithm_scope=experiment.objective in
                           ("galerkin", "orthogonal", "martingale"),
                  notes="Independent paper-based implementation; not authors' exact code")
    _write_json(result_path, result)
    _write_json(output/"progress.json", dict(update=seen, total=experiment.updates,
                                            status="complete", elapsed_seconds=training_seconds))
    print(f"{experiment.case}/{experiment.method}/{experiment.objective}/s{experiment.seed}: "
          f"RMSE={metrics['all_prefix_rmse']:.6g}, "
          f"residual={metrics['residual_rmse']:.6g}, "
          f"updates={seen}, seconds={training_seconds:.1f}", flush=True)
    return result


def _jobs(cases: list[str], methods: list[str], seeds: list[int],
          protocol: str, native_objectives: list[str], base: Experiment):
    for case in cases:
        for method in methods:
            if method == "pdgm":
                if protocol in ("native", "both"):
                    for seed in seeds:
                        yield replace(base, case=case, method=method,
                                      objective="galerkin", seed=seed)
                continue
            if protocol in ("adapted", "both"):
                for seed in seeds:
                    yield replace(base, case=case, method=method,
                                  objective="residual_adapted", seed=seed)
            if case == "asian" and protocol in ("native", "both"):
                for objective in native_objectives:
                    for seed in seeds:
                        yield replace(base, case=case, method=method,
                                      objective=objective, seed=seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "paper", "walltime"), default="smoke")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--protocol", choices=("native", "adapted", "both"), default="both")
    parser.add_argument("--native-objectives", default="orthogonal,martingale")
    parser.add_argument("--optimizer", choices=("controlled", "paper"), default="controlled")
    parser.add_argument("--sampling", choices=("fixed", "fresh"), default="fixed")
    parser.add_argument("--budget", choices=("updates", "walltime"), default="updates")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--output", type=Path, default=Path("runs/published_baselines"))
    parser.add_argument("--updates", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    base = Experiment(case="rt51", method="pdgm", objective="galerkin", seed=0)
    if args.profile == "smoke":
        base = replace(base, profile="smoke", steps=8, train_size=32,
            validation_size=16, test_size=16, batch=8, updates=2,
            validate_every=2, validation_paths=4, residual_paths=4,
            hidden=8, width=16, reference_points=41, reference_steps=400)
    elif args.profile == "walltime":
        base = replace(base, profile="walltime", steps=20, train_size=1024,
            validation_size=256, test_size=512, batch=64, updates=5120,
            validate_every=100, validation_paths=32, residual_paths=64,
            seconds=10.0, budget="walltime")
    base = replace(base, optimizer=args.optimizer, sampling=args.sampling, device=args.device,
                   budget="walltime" if args.profile == "walltime" else args.budget)
    if args.seconds is not None:
        base = replace(base, seconds=args.seconds)
    if args.steps is not None:
        base = replace(base, steps=args.steps)
    if args.updates is not None:
        base = replace(base, updates=args.updates)
    cases = args.cases.split(",")
    methods = args.methods.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    native_objectives = args.native_objectives.split(",")
    if not set(native_objectives) <= {"orthogonal", "martingale"}:
        raise ValueError("native objectives must be orthogonal or martingale")
    jobs = list(_jobs(cases, methods, seeds, args.protocol, native_objectives, base))
    if not jobs:
        raise ValueError("selection has no applicable jobs")
    for job in jobs:
        job.validate()
    if args.workers < 1 or (args.workers != 1 and base.budget == "walltime"):
        raise ValueError("walltime comparisons require workers=1")
    random.Random(73017).shuffle(jobs)
    manifest = dict(source_sha256=_source_hash(), jobs=[asdict(j) for j in jobs])
    if args.dry_run:
        print(json.dumps(manifest, indent=2)); return
    manifest_path = args.output/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Output manifest differs; use a fresh --output directory")
    _write_json(manifest_path, manifest)
    _write_json(args.output/"execution.json", dict(workers=args.workers,
        training_seconds_comparable=args.workers == 1,
        note="Concurrent update-budget jobs must not be ranked by training speed"))
    rows = []
    def record_result(job, result):
        rows.append(dict(case=job.case, method=job.method, objective=job.objective,
                         seed=job.seed, **result["metrics"]))
        _write_json(args.output/"summary.json", rows)
        print(f"[{len(rows)}/{len(jobs)}] completed {job.case}/{job.method}/{job.objective}/s{job.seed}", flush=True)
    if args.workers == 1:
        for job in jobs:
            directory = args.output/job.case/job.method/job.objective/job.budget/f"seed_{job.seed}"
            record_result(job, run_one(job, directory))
    else:
        failures = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(run_one, job,
                args.output/job.case/job.method/job.objective/job.budget/f"seed_{job.seed}"): job
                for job in jobs}
            for future in concurrent.futures.as_completed(tasks):
                job = tasks[future]
                try:
                    record_result(job, future.result())
                except Exception as exc:
                    failures.append(dict(config=asdict(job), error=repr(exc)))
                    _write_json(args.output/"failures.json", failures)
        if failures:
            raise RuntimeError(f"{len(failures)} failed jobs; see failures.json")
    from summarize_published_baselines import summarize
    summarize(args.output)


if __name__ == "__main__":
    main()
