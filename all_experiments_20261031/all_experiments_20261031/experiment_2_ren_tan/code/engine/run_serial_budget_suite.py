"""Serial, shuffled equal-walltime comparison of new baselines and SON controls."""
from __future__ import annotations
import json
import random
import time
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from run_published_baselines import Experiment, _jobs, _source_hash, _write_json, run_one
from solver import Config, run, source_hash, fingerprint
from summarize_published_baselines import summarize as summarize_baselines
from summarize import summarize as summarize_son
from benchmark_affinity import configure_serial_cpu

ROOT=Path(__file__).resolve().parents[1]


def archive_interrupted_timed_run(directory):
    """A timed run must restart its budget after interruption, not add another 10s."""
    if not directory.exists() or (directory/'result.json').exists():return
    base=(ROOT/'results').resolve()
    source=directory.resolve()
    if directory.is_symlink() or not source.is_relative_to(base):
        raise ValueError(f'Unexpected timed-run directory: {directory}')
    target=(base/'interrupted_timing'/str(time.time_ns())/source.relative_to(base)).resolve()
    if not target.is_relative_to(base):raise ValueError('Archive path escaped results')
    target.parent.mkdir(parents=True,exist_ok=True)
    source.rename(target)
    print(f'Preserved interrupted timed run in {target}; restarting its full budget',flush=True)


def main():
    affinity=configure_serial_cpu()
    print(f'Serial CPU affinity: {affinity}',flush=True)
    root=ROOT/'results/walltime_final';son_root=ROOT/'results/son_walltime_final'
    base=Experiment(case='rt51',method='pdgm',objective='galerkin',seed=0,
        profile='walltime',steps=20,train_size=1024,validation_size=256,test_size=512,
        updates=100000,budget='walltime',seconds=10.0,validate_every=100,
        validation_paths=32,residual_paths=64)
    baselines=list(_jobs(['rt51','rt52','rt53','asian'],['pdgm','siglstm','nrde'],
                         list(range(5)),'both',['orthogonal','martingale'],base))
    son_base=Config(steps=20,train_size=1024,validation_size=256,test_size=512,
        updates=100000,validate_every=100,validation_paths=32,residual_paths=64,
        k_test=32,k_residual=8,budget='walltime',seconds=10.0,stage='study')
    son=[replace(son_base,case=case,variant=variant,seed=seed)
         for case in ('rt51','rt52','rt53','asian')
         for variant in ('full','matched_deterministic_branch') for seed in range(5)]
    manifest=dict(source_sha256=_source_hash(),jobs=[asdict(j) for j in baselines])
    son_manifest=dict(source_sha256=source_hash(),jobs=[dict(config=asdict(j),
        config_sha256=fingerprint(j),directory=f'{j.case}/{j.budget}/{j.variant}/seed_{j.seed}') for j in son])
    for directory,data in ((root,manifest),(son_root,son_manifest)):
        p=directory/'manifest.json'
        if p.exists() and json.loads(p.read_text())!=data:raise RuntimeError(f'Manifest mismatch: {p}')
        _write_json(p,data)
        execution=dict(workers=1,training_seconds_comparable=True,
            shuffled_job_order=True,job_order_seed=94381,cpu_affinity=affinity,
            timing_harness_sha256=hashlib.sha256(Path(__file__).read_bytes()+
                Path(__file__).with_name('benchmark_affinity.py').read_bytes()).hexdigest())
        prior=directory/'execution.json'
        if prior.exists():
            previous=json.loads(prior.read_text())
            complete=len(list(directory.rglob('result.json')))==len(data['jobs'])
            if previous!=execution and not complete:
                raise RuntimeError(f'Timing protocol changed; preserve this attempt and use clean result directories: {directory}')
        else:_write_json(prior,execution)
    schedule=[('baseline',j) for j in baselines]+[('son',j) for j in son]
    random.Random(94381).shuffle(schedule)
    _write_json(ROOT/'results/serial_schedule.json',[
        dict(kind=kind,config=asdict(j)) for kind,j in schedule])
    for i,(kind,j) in enumerate(schedule,1):
        print(f'[{i}/{len(schedule)}] {kind} {j.case} seed={j.seed}',flush=True)
        if kind=='baseline':
            directory=root/j.case/j.method/j.objective/j.budget/f'seed_{j.seed}'
            archive_interrupted_timed_run(directory)
            run_one(j,directory)
        else:
            directory=son_root/j.case/j.budget/j.variant/f'seed_{j.seed}'
            archive_interrupted_timed_run(directory)
            run(j,directory)
        _write_json(ROOT/'results/serial_progress.json',dict(completed=i,total=len(schedule)))
    summarize_baselines(root);summarize_son(son_root)


if __name__=='__main__':main()
