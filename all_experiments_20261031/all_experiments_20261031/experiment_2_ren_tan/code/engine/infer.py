"""Load a saved model and reproduce predictions on an external .npy path array."""
import argparse
from pathlib import Path
import numpy as np
import torch
from diagnostics import load_evaluator
from solver import rng

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("paths",type=Path)
    p.add_argument("--output",type=Path,default=Path("predictions.npy"))
    p.add_argument("--branches",type=int,default=64);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();ev,c=load_evaluator(a.checkpoint)
    x=np.load(a.paths)
    if x.ndim!=3 or x.shape[2]!=3 or not np.isfinite(x).all():
        raise ValueError("Expected finite (paths, times, 3) raw physical features")
    gen=rng(c,a.seed);out=[]
    with torch.no_grad():
        for i in range(0,len(x),c.batch):out.append(ev.all_values(ev.tensor(x[i:i+c.batch]),a.branches,gen).numpy())
    a.output.parent.mkdir(parents=True,exist_ok=True);np.save(a.output,np.concatenate(out))

if __name__=="__main__":main()
