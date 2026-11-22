"""Independent reference refinement, stencil checks and frozen-model K sweeps."""
from __future__ import annotations
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from common import Standardization
from solver import Config, Evaluator, make_model, rng, write_json
from problems import sample_paths, make_splits, reference_values, residual_from_derivatives
from residual_operators import (exact_ren_tan_stencil_residual, asian_stencil_paths,
                               ren_tan_source_torch)
import ren_tan_robust_utility_common as robust
from summarize import write_csv


def load_evaluator(checkpoint):
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    c=replace(Config(**payload["config"]),device="cpu")
    torch.set_num_threads(c.threads)
    model=make_model(c);model.load_state_dict(payload["model_state_dict"]);model.eval()
    s=payload["standardization"]
    stats=Standardization(np.array(s["feature_mean"]).reshape(1,1,3),
                          np.array(s["feature_std"]).reshape(1,1,3),s["target_mean"],s["target_std"])
    return Evaluator(model,c,stats),c


def reference_audit(output):
    output.mkdir(parents=True,exist_ok=True)
    references=[];rows=[]
    # Same observation grid, progressively smaller internal time/space steps.
    for points,steps,width in ((81,400,.8),(121,800,.8),(161,1600,.8),(201,2400,.8),(161,1600,1.0)):
        r=robust.solve_reference(40,spatial_points=points,internal_steps=steps,domain_half_width=width)
        references.append(r)
        dx=2*width/(points-1)
        rows.append(dict(points=points,internal_steps=steps,half_width=width,
            initial_value=r.initial_value,diffusion_cfl=.09/steps/dx**2,
            transport_cfl=width/steps/dx,
            min_discrete_x_slope=float(np.diff(r.values,axis=1).min()/dx),
            max_discrete_x_slope=float(np.diff(r.values,axis=1).max()/dx)))
    paths=sample_paths("rt52",1024,40,np.random.default_rng(20261002))
    finest=robust.reference_labels(paths,references[3])
    for row,r in zip(rows,references):
        error=robust.reference_labels(paths,r)-finest
        row["all_prefix_rmse_to_201_grid"]=float(np.sqrt(np.mean(error**2)))
        row["outside_grid_fraction"]=float(np.mean((abs(paths[:,:,1])>r.x_grid[-1])|
                                                       (abs(paths[:,:,2])>r.integral_grid[-1])))
    write_csv(output/"reference_refinement.csv",rows)
    # Explicitly retain the mismatch with the printed figure, without inventing
    # an undocumented initial condition to explain it away.
    write_json(output/"reference_audit.json",dict(rows=rows,
        initial_state=[0,0],paper_figure_2_approximate_value=.129,
        reproduction_status="Printed equation/parameters at (0,0) do not reproduce the ~0.129 figure; unresolved source discrepancy",
        warning="Numerical grid is an approximate reference, not an analytic truth; refinement and domain effects must be reported"))
    return rows


def stencil_audit(output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for steps in (20,40,80):
        for eps in (.005,.01,.02):
            for case in ("rt51","asian"):
                p=sample_paths(case,128,steps,np.random.default_rng(33))
                values=[];t0=[]
                for j in range(steps):
                    if case=="rt51":
                        r=exact_ren_tan_stencil_residual(p[:,j,1],p[:,j,2],1/steps,eps)
                    else:
                        from geometric_asian_four_methods import conditional_geometric_asian_price
                        prefix=torch.tensor(p[:,:j+1],dtype=torch.float64)
                        flat,plus,minus=asian_stencil_paths(prefix,1/steps,eps)
                        def val(e):
                            a=e.numpy();t=a[:,0:1];s=a[:,1:2];g=a[:,2:3]
                            return torch.tensor(conditional_geometric_asian_price(t,s,t*np.log(g),number_of_steps=steps)[:,0])
                        u=val(prefix[:,-1]);f=val(flat[:,-1]);a=val(plus[:,-2]);b=val(minus[:,-2])
                        r=residual_from_derivatives(case,prefix[:,-1],u,(f-u)*steps,
                            (a-b)/(2*eps),(a-2*u+b)/eps**2).numpy()
                    values.append(r)
                a=np.stack(values,axis=1)
                rows.append(dict(case=case,steps=steps,epsilon=eps,rmse=float(np.sqrt(np.mean(a*a))),
                    initial_rmse=float(np.sqrt(np.mean(a[:,0]**2))),
                    preterminal_rmse=float(np.sqrt(np.mean(a[:,-1]**2))),
                    excluding_last_two_rmse=float(np.sqrt(np.mean(a[:,:-2]**2)))))
    write_csv(output/"analytic_stencil.csv",rows)
    # Document the printed x-y source inconsistency quantitatively.
    x=torch.linspace(-.8,.8,100,dtype=torch.float64);y=.3*torch.ones_like(x)
    q=x+y;printed=x-y
    sin=torch.sin(printed);cos=torch.cos(printed)
    printed_source=x*sin+.2*torch.relu(sin)+.2*torch.relu(-sin)+.02*torch.relu(cos)-.045*torch.relu(-cos)
    mismatch=ren_tan_source_torch(x,y)-printed_source
    write_json(output/"source_formula_audit.json",dict(
        equation="Ren-Tan (5.1)",printed_source_argument="x-y",printed_solution_argument="x+y",
        implemented_source_argument="x+y",reason="Direct substitution of the stated exact solution",
        rms_source_mismatch_on_audit_points=float(mismatch.square().mean().sqrt()),
        not_a_literal_replication_of_misprinted_source=True))
    return rows


@torch.no_grad()
def branch_audit(root,output,ks=(1,4,16,64),repetitions=5,paths=64):
    output.mkdir(parents=True,exist_ok=True)
    rows=[];dispersion=[]
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    for job in manifest["jobs"]:
        c0=job["config"]
        if c0["variant"]!="full" or c0["budget"]!="updates":continue
        folder=root/job["directory"]
        if not (folder/"result.json").exists():continue
        ev,c=load_evaluator(folder/"checkpoint.pt")
        splits=make_splits(c.case,(c.train_size,c.validation_size,c.test_size),c.steps,c.data_seed)
        test=splits["test"][:paths]
        truth=np.load(folder/"predictions.npz")["references"][:paths]
        tensor=ev.tensor(test)
        for k in ks:
            for repetition in range(repetitions):
                gen=rng(c,701001+repetition)
                pred=ev.all_values(tensor,k,gen).cpu().numpy()
                rows.append(dict(case=c.case,training_seed=c.seed,k=k,repetition=repetition,
                    rmse=float(np.sqrt(np.mean((pred-truth)**2))),initial_prediction=float(pred[:,0].mean()),
                    interpretation="same weights; auxiliary noise only"))
        # Sample stochastic outputs at fixed states to quantify dispersion.
        draws=[]
        for rep in range(32):
            draws.append(ev.all_values(tensor[:16],1,rng(c,880001+rep)).cpu().numpy())
        sd=np.std(np.stack(draws),axis=0,ddof=1)
        dispersion.append(dict(case=c.case,training_seed=c.seed,draws=32,
            mean_branch_sd=float(sd.mean()),max_branch_sd=float(sd.max()),
            mean_branch_sd_over_sqrt64=float(sd.mean()/8),
            interpretation="branch dispersion, not calibrated epistemic/solution uncertainty"))
    write_csv(output/"k_inference_runs.csv",rows);write_csv(output/"branch_dispersion.csv",dispersion)
    groups={}
    for row in rows:groups.setdefault((row["case"],row["training_seed"],row["k"]),[]).append(row["rmse"])
    summaries=[dict(case=key[0],training_seed=key[1],k=key[2],repetitions=len(v),
        rmse_noise_mean=float(np.mean(v)),rmse_noise_sd=float(np.std(v,ddof=1))) for key,v in sorted(groups.items())]
    write_csv(output/"k_inference_summary.csv",summaries)
    write_json(output/"k_audit_coverage.json",dict(training_runs=len(dispersion),
        expected_training_runs=sum(j["config"]["variant"]=="full" and j["config"]["budget"]=="updates" for j in manifest["jobs"]),
        ks=list(ks),repetitions=repetitions,paths=paths))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",choices=("reference","stencil","branches","all"),default="all")
    p.add_argument("--root",type=Path,default=Path("runs/study"))
    p.add_argument("--output",type=Path,default=Path("runs/diagnostics"))
    a=p.parse_args()
    if a.study in ("reference","all"):reference_audit(a.output)
    if a.study in ("stencil","all"):stencil_audit(a.output)
    if a.study in ("branches","all"):branch_audit(a.root,a.output)

if __name__=="__main__":main()
