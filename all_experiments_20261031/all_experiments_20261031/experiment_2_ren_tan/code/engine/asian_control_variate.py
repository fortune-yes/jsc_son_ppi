"""Conditional Monte Carlo pricing using a trained adapted hedge as control variate.

Implements the Sig-LSTM paper's post-training martingale control-variate step.
Exact GBM endpoints and Brownian bridge areas preserve the continuous geometric
payoff. Confidence intervals describe Monte Carlo sampling, not network noise.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import geometric_asian_four_methods as asian
from infer_published_baselines import load_model, test_paths
from published_baselines import build_paper_model


def conditional_paths(prefix, count, steps, generator):
    j = len(prefix)-1
    if j >= steps or prefix.shape != (j+1, 3):
        raise ValueError("A nonterminal (time_nodes,3) prefix is required")
    h = 1.0/steps
    if not np.allclose(prefix[:,0], np.arange(j+1)*h):
        raise ValueError("Prefix times do not match the trained fine grid")
    remaining = steps-j
    dw = np.sqrt(h)*generator.standard_normal((count, remaining))
    bridge = np.sqrt(h**3/12)*generator.standard_normal((count, remaining))
    x = np.empty((count, remaining+1)); x[:,0] = np.log(prefix[-1,1])
    drift = asian.R-0.5*asian.SIGMA**2
    x[:,1:] = x[:,0,None]+np.cumsum(drift*h+asian.SIGMA*dw, axis=1)
    integral0 = prefix[-1,0]*np.log(prefix[-1,2])
    integrals = integral0+np.cumsum(h*x[:,:-1]+0.5*drift*h*h+
                                     asian.SIGMA*(0.5*h*dw+bridge),axis=1)
    times = np.arange(j+1,steps+1)*h
    future = np.stack((np.broadcast_to(times,(count,remaining)),np.exp(x[:,1:]),
                       np.exp(integrals/times[None,:])),axis=-1)
    return np.concatenate((np.broadcast_to(prefix,(count,j+1,3)),future),axis=1)


@torch.no_grad()
def estimate(checkpoint: Path, prefix: np.ndarray, samples=4096, seed=72439):
    if samples<2:raise ValueError('At least two Monte Carlo samples are required')
    ev, config = load_model(checkpoint)
    if config.case != "asian" or config.objective != "martingale":
        raise ValueError("Control variates require an Asian martingale-trained checkpoint")
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    hedge = build_paper_model(config.method,hidden=config.hidden,width=config.width,
        depth=config.signature_depth or None,segment_length=config.segment_length,
        ode_steps=config.ode_steps).to(dtype=getattr(torch,config.dtype))
    hedge.load_state_dict(state["hedge"]);hedge.eval()
    j = len(prefix)-1
    nodes = sorted(set([j]+list(range(0,config.steps+1,config.native_time_stride))+[config.steps]))
    nodes = [n for n in nodes if n >= j]
    generator = np.random.default_rng(seed)
    plain, controlled = [], []
    for start in range(0,samples,config.batch):
        paths = conditional_paths(prefix,min(config.batch,samples-start),config.steps,generator)
        tensor = ev.tensor(paths)
        rows = torch.arange(len(paths)).repeat_interleave(len(nodes)-1)
        cols = torch.tensor(nodes[:-1]).repeat(len(paths))
        delta = (hedge.forward_selected((tensor-ev.mean)/ev.std,rows,cols)*ev.ys)
        delta = delta.view(len(paths),-1).numpy()
        discounted_asset = paths[:,nodes,1]*np.exp(-asian.R*paths[:,nodes,0])
        cv = np.sum(delta*np.diff(discounted_asset,axis=1),axis=1)
        payoff = np.maximum(paths[:,-1,2]-asian.STRIKE,0)
        t = prefix[-1,0]
        plain.append(np.exp(-asian.R*(1-t))*payoff)
        controlled.append(np.exp(asian.R*t)*(np.exp(-asian.R)*payoff-cv))
    plain, controlled = np.concatenate(plain), np.concatenate(controlled)
    t,s,a = prefix[-1]
    reference = float(asian.conditional_geometric_asian_price(np.array([t]),np.array([s]),
        np.array([t*np.log(a)]),number_of_steps=config.steps,target_mode="continuous")[0])
    def summary(values):
        mean=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(len(values)))
        return dict(mean=mean,standard_error=se,normal_95_interval=[mean-1.96*se,mean+1.96*se])
    return dict(samples=samples,seed=seed,prefix_index=j,reference=reference,
                method=config.method,training_seed=config.seed,conditional_prefix=prefix.tolist(),
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                plain_mc=summary(plain),hedge_control_variate=summary(controlled),
                variance_reduction_ratio=float(plain.var(ddof=1)/max(controlled.var(ddof=1),1e-30)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--prefix",type=Path)
    parser.add_argument("--time-index",type=int,default=20)
    parser.add_argument("--samples",type=int,default=4096)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.prefix:
        prefix=np.load(args.prefix)
    else:
        _,config=load_model(args.checkpoint)
        prefix=test_paths(config)[0,:args.time_index+1]
    report=estimate(args.checkpoint,prefix,args.samples)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,indent=2))
