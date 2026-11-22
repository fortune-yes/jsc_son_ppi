"""Experiment 2 only: Ren-Tan residual study, preserving the archived engine.

Stages: smoke (four tiny jobs, original model dimensions), main (4 x 5 seeds),
time (serial, pinned CPU, 4 x 5 seeds). All output is separate from the archive.
"""
from pathlib import Path
from dataclasses import asdict, replace
import argparse, json, sys, random
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code/engine'))
from solver import Config, run, source_hash
from run_published_baselines import Experiment, run_one, _source_hash
from benchmark_affinity import configure_serial_cpu

def plan(stage):
    son=Config(case='rt51',variant='full')
    base=Experiment(case='rt51',method='pdgm',objective='galerkin',seed=0)
    seeds=list(range(5))
    if stage=='smoke':
        # Keep the GRU/model dimensions; only reduce data, grid and iterations.
        kwargs=dict(steps=4,train_size=32,validation_size=16,test_size=16,batch=8,
                    updates=2,validate_every=2,validation_paths=4,residual_paths=4)
        son=replace(son,**kwargs,k_test=4,k_residual=2,stage='smoke')
        base=replace(base,**kwargs,profile='smoke');seeds=[0]
    elif stage=='time':
        kwargs=dict(steps=20,train_size=1024,validation_size=256,test_size=512,
                    updates=100000,validate_every=100,validation_paths=32,
                    residual_paths=64,budget='walltime',seconds=10.0)
        son=replace(son,**kwargs,k_test=32,k_residual=8,stage='study')
        base=replace(base,**kwargs,profile='walltime')
    jobs=[]
    for seed in seeds:
        jobs.append(('son',replace(son,seed=seed)))
        for method,obj in [('pdgm','galerkin'),('siglstm','residual_adapted'),('nrde','residual_adapted')]:
            jobs.append((method,replace(base,method=method,objective=obj,seed=seed)))
    if stage=='time':random.Random(94381).shuffle(jobs)
    for _,c in jobs:c.validate()
    return jobs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['smoke','main','time'],default='smoke')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    jobs=plan(args.stage)
    manifest={'experiment':2,'case':'rt51','stage':args.stage,
              'source_sha256':{'son':source_hash(),'baselines':_source_hash()},
              'jobs':[{'method':m,'config':asdict(c)} for m,c in jobs]}
    if args.dry_run:print(json.dumps(manifest,indent=2));return
    out=args.output_dir or HERE/'reproduction'/args.stage
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Choose a new --output-dir: {out}')
    out.mkdir(parents=True,exist_ok=True)
    manifest['cpu_affinity']=configure_serial_cpu() if args.stage=='time' else None
    manifest['execution']='serial; one tensor thread per job'
    manifest['timing_note']='New machine and reduced four-method schedule; historical seconds are not guaranteed.'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    results=[]
    for i,(method,c) in enumerate(jobs,1):
        print(f'[{i}/{len(jobs)}] Experiment 2 {method} seed {c.seed}',flush=True)
        target=out/method/f'seed_{c.seed}'
        result=run(c,target) if method=='son' else run_one(c,target)
        results.append({'method':method,'seed':c.seed,'metrics':result['metrics']})
        (out/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

if __name__=='__main__':main()
