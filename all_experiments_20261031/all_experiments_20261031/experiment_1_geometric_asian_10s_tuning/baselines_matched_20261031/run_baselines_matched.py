"""Run PDGM, Sig-LSTM and NRDE under the final SON geometric-Asian 10 s setup.

The SON settings are read from ../final/manifest.json (candidate 'tuned'), not
typed here.  Training uses the archived ``run_published_baselines.run_one``
unchanged.  Two fixed configurations are run for every baseline, both declared
before any result was seen:

* ``matched``: SON's final tuned settings, wherever the baseline code reads them
  (learning rate, terminal weight, batch, validation interval, ...);
* ``own_defaults``: the baselines' archived default hyper-parameters (control).

Test RMSE is computed once per run by run_one and is never used for selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SON_DIR = HERE.parent
ENGINE = SON_DIR.parent / "experiment_2_ren_tan" / "code" / "engine"
sys.path.insert(0, str(ENGINE))

from run_published_baselines import Experiment, _source_hash, _write_json, run_one  # noqa: E402
from benchmark_affinity import configure_serial_cpu  # noqa: E402

METHODS = (("pdgm", "galerkin"), ("siglstm", "residual_adapted"), ("nrde", "residual_adapted"))


def son_final():
    manifest = json.loads((SON_DIR / "final" / "manifest.json").read_text(encoding="utf-8"))
    cfg = next(j["config"] for j in manifest["jobs"] if j["candidate"] == "tuned")
    return manifest["spec"]["seeds"], manifest["spec"]["order_seed"], cfg


def build_jobs(spec_name, seeds, son_cfg):
    # Settings shared by both configurations (identical to the SON final run).
    common = dict(case="asian", profile="walltime", data_seed=son_cfg["data_seed"],
                  steps=son_cfg["steps"], train_size=son_cfg["train_size"],
                  validation_size=son_cfg["validation_size"], test_size=son_cfg["test_size"],
                  updates=son_cfg["updates"], budget="walltime", seconds=son_cfg["seconds"],
                  validation_paths=son_cfg["validation_paths"], residual_paths=son_cfg["residual_paths"],
                  epsilon=son_cfg["epsilon"], hidden=son_cfg["latent"], width=son_cfg["width"],
                  dtype=son_cfg["dtype"], device=son_cfg["device"], threads=son_cfg["threads"],
                  optimizer="controlled", sampling="fixed")
    if spec_name == "matched":
        common.update(learning_rate=son_cfg["learning_rate"], terminal_weight=son_cfg["terminal_weight"],
                      batch=son_cfg["batch"], validate_every=son_cfg["validate_every"])
    elif spec_name == "own_defaults":
        common.update(validate_every=son_cfg["validate_every"], batch=son_cfg["batch"])  # lr=1e-3, tw=10 defaults
    else:
        raise ValueError(spec_name)
    jobs = []
    for method, objective in METHODS:
        for seed in seeds:
            jobs.append((spec_name, Experiment(method=method, objective=objective, seed=seed, **common)))
    return jobs


def mean_std(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def summarize(out: Path):
    rows = []
    for f in sorted(out.glob("runs/*/*/seed_*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c, m = r["config"], r["metrics"]
        rows.append(dict(setting=f.parents[2].name, method=c["method"], objective=c["objective"],
                         seed=c["seed"], learning_rate=c["learning_rate"], terminal_weight=c["terminal_weight"],
                         batch=c["batch"], validate_every=c["validate_every"], updates=m["updates"],
                         best_update=m["best_update"], training_seconds=m["training_seconds"],
                         overrun_seconds=m["budget_overrun_seconds"], parameters=m["parameters"],
                         best_validation_objective=m["validation_objective"],
                         test_rmse=m["all_prefix_rmse"], test_residual_rmse=m["residual_rmse"],
                         config_sha256=r["config_sha256"]))
    if not rows:
        return
    with (out / "baseline_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = []
    for key in sorted({(r["setting"], r["method"]) for r in rows}):
        g = [r for r in rows if (r["setting"], r["method"]) == key]
        tm, ts = mean_std([r["test_rmse"] for r in g])
        agg.append(dict(setting=key[0], method=key[1], objective=g[0]["objective"], n_seeds=len(g),
                        test_rmse_mean=tm, test_rmse_std=ts,
                        updates_min=min(r["updates"] for r in g), updates_max=max(r["updates"] for r in g),
                        seconds_min=min(r["training_seconds"] for r in g),
                        seconds_max=max(r["training_seconds"] for r in g),
                        parameters=g[0]["parameters"]))
    with (out / "baseline_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--settings", default="matched,own_defaults")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    seeds, order_seed, son_cfg = son_final()
    jobs = []
    for s in args.settings.split(","):
        jobs += build_jobs(s, seeds, son_cfg)
    for _, e in jobs:
        e.validate()
    random.Random(order_seed).shuffle(jobs)
    manifest = dict(son_final_config=son_cfg, seeds=seeds, order_seed=order_seed, source_sha256=_source_hash(),
                    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    jobs=[dict(setting=s, config=asdict(e)) for s, e in jobs])
    if args.dry_run:
        for s, e in jobs:
            print(s, e.method, e.objective, e.seed, e.learning_rate, e.terminal_weight, e.batch, e.validate_every)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    mpath = args.out / "manifest.json"
    if mpath.exists() and json.loads(mpath.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Manifest differs from existing; use a new --out")
    affinity = configure_serial_cpu()
    _write_json(mpath, manifest)
    _write_json(args.out / "execution.json", dict(
        serial=True, shuffled_job_order=True, order_seed=order_seed,
        cpu_affinity={k: v for k, v in affinity.items() if k != "processor_cores"},
        started=time.strftime("%Y-%m-%d %H:%M:%S")))
    failures = []
    for i, (setting, e) in enumerate(jobs, 1):
        target = args.out / "runs" / setting / e.method / f"seed_{e.seed}"
        if (target / "result.json").exists():
            print(f"[{i}/{len(jobs)}] skip existing", flush=True)
            continue
        if target.exists():
            target = target.with_name(f"seed_{e.seed}_retry_{time.time_ns()}")
        try:
            r = run_one(e, target)
            m = r["metrics"]
            print(f"[{i}/{len(jobs)}] {setting} {e.method} seed={e.seed} updates={m['updates']} "
                  f"t={m['training_seconds']:.3f}s test_rmse={m['all_prefix_rmse']:.5f}", flush=True)
        except Exception as exc:
            failures.append(dict(setting=setting, method=e.method, seed=e.seed, error=repr(exc),
                                 trace=traceback.format_exc()))
            _write_json(args.out / "failures.json", failures)
            print(f"[{i}/{len(jobs)}] FAILED {setting} {e.method} seed={e.seed}: {exc!r}", flush=True)
    summarize(args.out)
    print("done; failures:", len(failures), flush=True)


if __name__ == "__main__":
    main()
