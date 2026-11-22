"""One command for paired-seed residual, branch ablation and fair-budget studies."""
from __future__ import annotations
import argparse
import itertools
import json
import concurrent.futures
import random
from dataclasses import asdict, replace
from pathlib import Path
from solver import Config, VARIANTS, run, write_json, fingerprint, source_hash
from problems import CASES


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--profile", choices=("smoke","study","paper"), default="paper")
    p.add_argument("--cases", default=",".join(CASES))
    p.add_argument("--variants", default="full,deterministic_branch,matched_deterministic_branch,pointwise_mlp_encoder")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--budgets", default="updates", help="updates,walltime or both comma separated")
    p.add_argument("--output", type=Path, default=Path("runs/paper"))
    p.add_argument("--device", default=None)
    p.add_argument("--updates", type=int)
    p.add_argument("--seconds", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--k-train", type=int)
    p.add_argument("--activation", choices=("elu","silu","tanh"))
    p.add_argument("--objective", choices=("residual","supervised"))
    p.add_argument("--workers", type=int, default=1,
                   help="Independent training processes; walltime studies require 1")
    p.add_argument("--shuffle-jobs",action="store_true",
                   help="Fixed randomized execution order (seed 73017), useful for timing studies")
    p.add_argument("--dry-run", action="store_true")
    args=p.parse_args(argv)
    base=Config()
    if args.profile=="smoke":
        base=replace(base,steps=8,train_size=64,validation_size=32,test_size=32,batch=16,
            updates=8,validate_every=8,validation_paths=8,residual_paths=8,k_test=4,k_residual=2,
            latent=8,width=16,reference_points=41,reference_steps=400,seconds=2,stage="smoke")
    elif args.profile=="study":
        base=replace(base,steps=20,train_size=1024,validation_size=256,test_size=512,
            updates=800,validate_every=100,validation_paths=32,residual_paths=64,
            k_test=32,k_residual=8,seconds=30,stage="study")
    if args.config:
        raw=json.loads(args.config.read_text(encoding="utf-8"))
        base=replace(base,**raw.get("base",{}))
        cases=raw.get("cases",args.cases.split(","))
        variants=raw.get("variants",args.variants.split(","))
        seeds=raw.get("seeds",list(map(int,args.seeds.split(","))))
        budgets=raw.get("budgets",args.budgets.split(","))
    else:
        cases,variants,seeds,budgets=(args.cases.split(","),args.variants.split(","),
            list(map(int,args.seeds.split(","))),args.budgets.split(","))
    for field in ("device","updates","seconds","steps","k_train","activation","objective"):
        value=getattr(args,field)
        if value is not None:
            base=replace(base,**{field:value})
    for items,name in ((cases,"cases"),(variants,"variants"),(seeds,"seeds"),(budgets,"budgets")):
        if not items or len(set(items))!=len(items):
            raise ValueError(f"Empty or duplicate {name}")
    jobs=[replace(base,case=case,variant=variant,seed=seed,budget=budget)
          for case,budget,variant,seed in itertools.product(cases,budgets,variants,seeds)]
    if args.shuffle_jobs:
        random.Random(73017).shuffle(jobs)
    for c in jobs:
        c.validate()
    if args.workers < 1 or (args.workers > 1 and "walltime" in budgets):
        raise ValueError("Use positive workers and workers=1 for walltime comparisons")
    manifest=dict(source_sha256=source_hash(),jobs=[dict(config=asdict(c),config_sha256=fingerprint(c),
        directory=f"{c.case}/{c.budget}/{c.variant}/seed_{c.seed}") for c in jobs])
    if args.dry_run:
        print(json.dumps(manifest,indent=2)); return
    previous=args.output/"manifest.json"
    if previous.exists() and json.loads(previous.read_text(encoding="utf-8"))!=manifest:
        raise ValueError("Manifest changed; use a new output directory to avoid mixing experiments")
    write_json(previous,manifest)
    write_json(args.output/"execution.json",dict(workers=args.workers,
        shuffled_job_order=args.shuffle_jobs,job_order_seed=73017 if args.shuffle_jobs else None,
        training_seconds_comparable=args.workers==1,
        timing_note="Other system workloads can still affect timings; parallel runs compare updates, not speed"))
    failures=[]
    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run,c,args.output/job["directory"]):job
                     for c,job in zip(jobs,manifest["jobs"])}
            for index,future in enumerate(concurrent.futures.as_completed(futures),1):
                job=futures[future]
                try:
                    future.result()
                    print(f"[{index}/{len(jobs)}] completed {job['directory']}",flush=True)
                except Exception as exc:
                    failures.append(dict(directory=job["directory"],error=repr(exc)))
                    write_json(args.output/"failures.json",failures)
                    raise
        from summarize import summarize
        summarize(args.output)
        return
    for index,(c,job) in enumerate(zip(jobs,manifest["jobs"]),1):
        print(f"[{index}/{len(jobs)}] {job['directory']}",flush=True)
        try:
            run(c,args.output/job["directory"])
        except Exception as exc:
            failures.append(dict(directory=job["directory"],error=repr(exc)))
            write_json(args.output/"failures.json",failures)
            raise
    from summarize import summarize
    summarize(args.output)


if __name__=="__main__":
    main()
