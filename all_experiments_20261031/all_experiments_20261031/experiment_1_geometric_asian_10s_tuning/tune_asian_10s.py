"""Hyper-parameter tuning harness for the geometric-Asian SON 10-second budget.

The training loop below is a line-for-line copy of ``solver.run`` (case='asian',
variant='full', budget='walltime') from the archived engine.  Model, data,
residual operator, validation objective and the timing rule are imported from
the engine unchanged.  Differences from solver.run, all outside the timed loop:

* no test metric is computed in mode 'tune' (only in mode 'final');
* after the timer stops, label-based validation RMSE is computed for the
  selected checkpoint and for the cutoff state;
* evaluation chunking is fixed at 64 paths so that Monte-Carlo branch noise at
  evaluation does not depend on the tuned training batch size;
* per-update training loss is kept in memory (no extra synchronisation on CPU).

Timed region (identical to solver.run): starts after data generation,
standardisation, model/optimizer construction; includes periodic validation,
history.json writes and best-state copies; excludes validation-RMSE / test
evaluation and checkpoint saving.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[0] / "experiment_2_ren_tan" / "code" / "engine"
sys.path.insert(0, str(ENGINE))

from solver import (Config, Evaluator, evaluate, fingerprint, make_model, rng,  # noqa: E402
                    source_hash, sync, validation, write_json)
from problems import make_splits, reference_values, terminal_values  # noqa: E402
from common import count_parameters, fit_standardization, set_seed  # noqa: E402
from benchmark_affinity import configure_serial_cpu  # noqa: E402

EVAL_CHUNK = 64
OVERRUN_FLAG_SECONDS = 0.25

# Protocol of the archived asian 10 s SON run (run_serial_budget_suite.py).
BASE = Config(case="asian", variant="full", steps=20, train_size=1024,
              validation_size=256, test_size=512, updates=100000,
              validate_every=100, validation_paths=32, residual_paths=64,
              k_test=32, k_residual=8, budget="walltime", seconds=10.0,
              stage="study")
TUNABLE = ("learning_rate", "terminal_weight", "batch", "k_train", "validate_every")


def harness_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@torch.no_grad()
def label_metrics(model, c, stats, paths):
    """Prediction RMSE against the analytic conditional price (all prefixes)."""
    ce = replace(c, batch=EVAL_CHUNK)
    ev = Evaluator(model, ce, stats)
    model.eval()
    gen = rng(ce, ce.data_seed + 92001)
    pred = np.concatenate([
        ev.all_values(ev.tensor(paths[o:o + EVAL_CHUNK]), ce.k_test, gen).cpu().numpy()
        for o in range(0, len(paths), EVAL_CHUNK)])
    err = pred - reference_values(ce.case, paths, None)
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
                interior_rmse=float(np.sqrt(np.mean(err[:, :-1] ** 2))),
                terminal_rmse=float(np.sqrt(np.mean(err[:, -1] ** 2))))


def train_one(c: Config, out: Path, mode: str):
    assert mode in ("tune", "final")
    c.validate()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(c.threads)
    set_seed(c.seed)
    splits = make_splits(c.case, (c.train_size, c.validation_size, c.test_size), c.steps, c.data_seed)
    stats = fit_standardization(splits["train"], terminal_values(c.case, splits["train"])[:, None])
    model = make_model(c)
    ev = Evaluator(model, c, stats)
    train_paths = ev.tensor(splits["train"])
    terminal = ev.tensor(terminal_values(c.case, splits["train"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.learning_rate, weight_decay=1e-5)
    data_rng = np.random.default_rng(c.seed + 17001)
    gen = rng(c, c.seed + 18001)
    best_value, best_step, best_state = math.inf, 0, None
    history, losses = [], []
    seen = 0
    sync(c)
    started = time.perf_counter()                      # ---- timer starts (as solver.run)
    optimization_seconds = 0.0
    for update in range(1, c.updates + 1):
        sync(c)
        elapsed = time.perf_counter() - started
        if c.budget == "walltime" and elapsed >= c.seconds and best_state is not None:
            break
        model.train()
        ids = data_rng.integers(0, c.train_size, size=c.batch)
        paths, target = train_paths[ids], terminal[ids]
        j = (update - 1) % c.steps
        progress = (update - 1) / c.updates if c.budget == "updates" else min(elapsed / c.seconds, 1)
        lr = c.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        opt_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        r = ev.residual(paths[:, :j + 1], c.k_train, gen)
        p = ev.terminal(paths, c.k_train, gen)
        loss = r.square().mean() + c.terminal_weight * (p - target).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {update}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sync(c)
        optimization_seconds += time.perf_counter() - opt_start
        seen = update
        losses.append(loss.detach())
        if update % c.validate_every == 0 or update == c.updates or best_state is None:
            val, rp, tp = validation(ev, splits["validation"], c)
            sync(c)
            history.append(dict(update=update, train_objective=float(loss.detach()),
                                validation_objective=val, validation_residual_mse=rp,
                                validation_terminal_mse=tp, learning_rate=lr,
                                elapsed_seconds=time.perf_counter() - started))
            write_json(out / "history.json", history)
            if val < best_value:
                best_value, best_step = val, update
                best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
    sync(c)
    training_seconds = time.perf_counter() - started   # ---- timer stops
    cutoff_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
    train_loss = [float(x) for x in losses]

    model.load_state_dict(best_state)
    val_selected = label_metrics(model, c, stats, splits["validation"])
    metrics = dict(validation_rmse=val_selected["rmse"],
                   validation_interior_rmse=val_selected["interior_rmse"],
                   validation_terminal_rmse=val_selected["terminal_rmse"])
    if mode == "final":
        te, predictions, truth, residuals = evaluate(
            Evaluator(model, replace(c, batch=EVAL_CHUNK), stats), splits["test"],
            replace(c, batch=EVAL_CHUNK), None)
        metrics.update({f"test_{k}": v for k, v in te.items()})
        np.savez_compressed(out / "predictions.npz", predictions=predictions,
                            references=truth, residuals=residuals)
    model.load_state_dict(cutoff_state)
    metrics["cutoff_state_validation_rmse"] = label_metrics(model, c, stats, splits["validation"])["rmse"]

    torch.save(dict(config=asdict(c), model_state_dict=best_state, best_update=best_step,
                    standardization=stats.to_jsonable()), out / "checkpoint.pt")
    torch.save(dict(config=asdict(c), model_state_dict=cutoff_state, update=seen,
                    standardization=stats.to_jsonable()), out / "cutoff_checkpoint.pt")
    write_json(out / "train_loss.json", train_loss)
    overrun = max(0.0, training_seconds - c.seconds) if c.budget == "walltime" else 0.0
    result = dict(
        status="complete", mode=mode, config=asdict(c), config_sha256=fingerprint(c),
        solver_source_sha256=source_hash(), harness_sha256=harness_hash(),
        seed=c.seed, updates=seen, best_update=best_step,
        training_seconds=training_seconds, optimization_seconds=optimization_seconds,
        budget_overrun_seconds=overrun, overrun_flag=overrun > OVERRUN_FLAG_SECONDS,
        parameters=count_parameters(model), best_validation_objective=best_value,
        metrics=metrics, test_used=mode == "final",
        checkpoint_selector="validation residual + terminal objective (no labels)",
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         numpy=np.__version__, platform=platform.platform(),
                         processor=platform.processor(), threads=c.threads, device=c.device))
    write_json(out / "result.json", result)
    return result


def build_jobs(spec):
    base = replace(BASE, **spec.get("base", {}))
    jobs = []
    for cid, overrides in spec["candidates"].items():
        for key in overrides:
            if key not in TUNABLE:
                raise ValueError(f"{key} is not an allowed tunable parameter")
        for seed in spec["seeds"]:
            jobs.append((cid, replace(base, seed=seed, **overrides)))
    random.Random(spec["order_seed"]).shuffle(jobs)
    return jobs


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def summarize(out: Path, mode):
    rows = []
    for f in sorted(out.glob("runs/*/seed_*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        m = r["metrics"]
        rows.append(dict(candidate=f.parents[1].name, seed=r["seed"], learning_rate=c["learning_rate"],
                         terminal_weight=c["terminal_weight"], batch=c["batch"], k_train=c["k_train"],
                         validate_every=c["validate_every"], updates=r["updates"], best_update=r["best_update"],
                         training_seconds=r["training_seconds"], overrun_seconds=r["budget_overrun_seconds"],
                         overrun_flag=r["overrun_flag"], validation_rmse=m["validation_rmse"],
                         cutoff_state_validation_rmse=m["cutoff_state_validation_rmse"],
                         test_rmse=m.get("test_all_prefix_rmse", ""),
                         test_residual_rmse=m.get("test_residual_rmse", ""),
                         config_sha256=r["config_sha256"]))
    if not rows:
        return
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = []
    for cid in sorted({r["candidate"] for r in rows}):
        g = [r for r in rows if r["candidate"] == cid]
        vm, vs = mean_std([r["validation_rmse"] for r in g])
        item = dict(candidate=cid, n_seeds=len(g), learning_rate=g[0]["learning_rate"],
                    terminal_weight=g[0]["terminal_weight"], batch=g[0]["batch"],
                    k_train=g[0]["k_train"], validate_every=g[0]["validate_every"],
                    validation_rmse_mean=vm, validation_rmse_std=vs,
                    updates_mean=float(np.mean([r["updates"] for r in g])),
                    updates_min=min(r["updates"] for r in g), updates_max=max(r["updates"] for r in g),
                    seconds_mean=float(np.mean([r["training_seconds"] for r in g])),
                    seconds_max=max(r["training_seconds"] for r in g),
                    overrun_flags=sum(bool(r["overrun_flag"]) for r in g))
        if mode == "final":
            tm, ts = mean_std([r["test_rmse"] for r in g])
            item.update(test_rmse_mean=tm, test_rmse_std=ts)
        agg.append(item)
    agg.sort(key=lambda x: x["validation_rmse_mean"])
    with (out / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("tune", "final"), required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
    jobs = build_jobs(spec)
    if args.dry_run:
        for cid, c in jobs:
            print(cid, c.seed, {k: getattr(c, k) for k in TUNABLE})
        return
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(spec=spec, mode=args.mode, solver_source_sha256=source_hash(),
                    harness_sha256=harness_hash(), jobs=[dict(candidate=cid, config=asdict(c)) for cid, c in jobs])
    mpath = args.out / "manifest.json"
    if mpath.exists() and json.loads(mpath.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Manifest differs from the existing one; use a new --out directory")
    affinity = configure_serial_cpu()
    write_json(mpath, manifest)
    write_json(args.out / "execution.json", dict(
        serial=True, shuffled_job_order=True, order_seed=spec["order_seed"],
        cpu_affinity={k: v for k, v in affinity.items() if k != "processor_cores"},
        started=time.strftime("%Y-%m-%d %H:%M:%S")))
    failures = []
    for i, (cid, c) in enumerate(jobs, 1):
        target = args.out / "runs" / cid / f"seed_{c.seed}"
        if (target / "result.json").exists():
            print(f"[{i}/{len(jobs)}] skip existing {cid} seed {c.seed}", flush=True)
            continue
        if target.exists():
            target = target.with_name(f"seed_{c.seed}_retry_{time.time_ns()}")
        try:
            r = train_one(c, target, args.mode)
            m = r["metrics"]
            print(f"[{i}/{len(jobs)}] {cid} seed={c.seed} updates={r['updates']} "
                  f"t={r['training_seconds']:.3f}s val_rmse={m['validation_rmse']:.5f}"
                  + (f" test_rmse={m['test_all_prefix_rmse']:.5f}" if args.mode == "final" else ""),
                  flush=True)
        except Exception as exc:  # recorded, never silently dropped
            failures.append(dict(candidate=cid, seed=c.seed, error=repr(exc), trace=traceback.format_exc()))
            write_json(args.out / "failures.json", failures)
            print(f"[{i}/{len(jobs)}] FAILED {cid} seed={c.seed}: {exc!r}", flush=True)
    summarize(args.out, args.mode)
    print("done; failures:", len(failures), flush=True)


if __name__ == "__main__":
    main()
