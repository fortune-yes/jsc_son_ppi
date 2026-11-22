"""Rebuild tables/figures from completed runs; never substitutes archived numbers."""
from __future__ import annotations
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
from solver import write_json

METRICS=("all_prefix_rmse","interior_rmse","terminal_rmse","residual_rmse",
         "initial_abs_error","training_seconds","optimization_seconds","prediction_seconds",
         "parameters","updates","best_update","branch_endpoint_samples","encoder_nodes")


def write_csv(path,rows):
    if not rows: return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(root):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    rows=[];missing=[];groups=defaultdict(list)
    for job in manifest["jobs"]:
        file=root/job["directory"]/"result.json"
        if not file.exists():
            missing.append(job["directory"]);continue
        result=json.loads(file.read_text(encoding="utf-8"))
        if result["config_sha256"]!=job["config_sha256"] or result["source_sha256"]!=manifest["source_sha256"]:
            raise ValueError(f"Result provenance mismatch: {file}")
        c=result["config"];m=result["metrics"]
        row={k:c[k] for k in ("case","budget","variant","seed","stage","objective","k_train")}
        row.update({k:m[k] for k in METRICS})
        row["eligible_comparison"]=not (c["case"]=="rt53" and c["variant"]=="Sig-LSTM")
        row["test_data_sha256"]=result["test_data_sha256"]
        row["directory"]=job["directory"]
        rows.append(row);groups[(c["case"],c["budget"],c["variant"])].append(row)
    aggregates=[]
    for (case,budget,variant),items in sorted(groups.items()):
        r=dict(case=case,budget=budget,variant=variant,n=len(items))
        r["eligible_comparison"]=all(x["eligible_comparison"] for x in items)
        for metric in METRICS:
            data=np.array([x[metric] for x in items])
            r[metric+"_mean"]=float(data.mean())
            r[metric+"_sd"]=float(data.std(ddof=1)) if len(data)>1 else None
        aggregates.append(r)
    paired=[]
    for (case,budget,variant),items in groups.items():
        if variant=="full":continue
        if not all(item["eligible_comparison"] for item in items):continue
        control={x["seed"]:x for x in groups.get((case,budget,"full"),[])}
        differences=[]
        for item in items:
            if item["seed"] not in control:continue
            full=control[item["seed"]]
            if full["test_data_sha256"]!=item["test_data_sha256"]:
                raise ValueError("Unpaired test split")
            if budget=="updates" and full["updates"]!=item["updates"]:
                raise ValueError("Equal-update comparison has unequal update counts")
            if variant=="matched_deterministic_branch" and full["parameters"]!=item["parameters"]:
                raise ValueError("Matched deterministic parameter counts differ")
            differences.append(item["all_prefix_rmse"]-full["all_prefix_rmse"])
        paired.append(dict(case=case,budget=budget,variant=variant,n=len(differences),
            rmse_difference_variant_minus_full_mean=float(np.mean(differences)) if differences else None,
            rmse_difference_sd=float(np.std(differences,ddof=1)) if len(differences)>1 else None))
    write_csv(root/"runs.csv",rows);write_csv(root/"summary.csv",aggregates);write_csv(root/"paired.csv",paired)
    write_json(root/"coverage.json",dict(expected=len(manifest["jobs"]),completed=len(rows),missing=missing))
    lines=["# 实际运行结果", "", f"完成 {len(rows)}/{len(manifest['jobs'])} 个计划训练。", "",
        "rt51=(5.1)，rt52=(5.2)，rt53=(5.3) 状态表示对照；rt52 与 rt53 是同一鲁棒效用问题。",
        "数值为独立训练种子的均值 ± 样本标准差；路径前缀不作为独立重复。", "",
        "| 方程 | 预算 | 方法 | 种子数 | 解 RMSE | 残差 RMSE | 训练秒 |",
        "|---|---|---|---:|---:|---:|---:|"]
    def fmt(r,k):
        v=r[k+"_mean"];s=r[k+"_sd"]
        return f"{v:.4g} ± {s:.2g}" if s is not None else f"{v:.4g}（单次）"
    for r in aggregates:
        if not r["eligible_comparison"]:
            lines.append(f"| {r['case']} | {r['budget']} | {r['variant']} | {r['n']} | N/A | N/A | N/A |")
            continue
        lines.append(f"| {r['case']} | {r['budget']} | {r['variant']} | {r['n']} | "
            f"{fmt(r,'all_prefix_rmse')} | {fmt(r,'residual_rmse')} | {fmt(r,'training_seconds')} |")
    lines += ["", "等更新数不代表等 FLOPs：分支数、参数量、计算节点数和耗时单独报告。",
        "主实验及中等预算实验使用并发进程，其训练秒数只作运行记录，不用于速度排名。只有隔离串行的 walltime 矩阵用于等时间比较。",
        "PDGM、Sig-LSTM、NRDE 是继承代码中的架构探针，采用共同残差目标，不是原始方法的忠实复现。",
        "walltime 包含训练循环内验证；允许一个验证区间的超时，逐次结果记录实际超时。",
        "确定性分支重新训练；matched 控制保留同样的扩散网络参数，使用固定噪声方向。",
        "残差方法只使用方程与终端值；参考解只在训练结束后评估。",
        "有限差分残差较小不构成连续 PPDE 收敛证明，分支离散度不等于校准置信区间。",
        "study 是独立的中等预算实验，不能冒充 paper 配置的结果。smoke 仅用于代码检查。",
        "所有结论须基于本目录的实际结果，不预设随机分支优于确定性分支。"]
    lines += ["", "rt53 的 Sig-LSTM 增量签名在单节点输入上恒为零，无法观察状态；其原始记录保留，主表记 N/A，禁止纳入公平性能排名。"]
    if missing:lines += ["", "未完成运行："]+[f"- {x}" for x in missing]
    (root/"REPORT_CN.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if rows:
        cache=Path.cwd()/"work"/"matplotlib"
        cache.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR",str(cache.resolve()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cases=list(dict.fromkeys(r["case"] for r in rows))
        fig,axes=plt.subplots(1,len(cases),figsize=(4.4*len(cases),4.5),squeeze=False)
        for ax,case in zip(axes[0],cases):
            selected=[r for r in aggregates if r["case"]==case and r["budget"]=="updates" and r["eligible_comparison"]]
            if not selected:selected=[r for r in aggregates if r["case"]==case and r["eligible_comparison"]]
            ax.bar(range(len(selected)),[r["all_prefix_rmse_mean"] for r in selected],
                yerr=[r["all_prefix_rmse_sd"] or 0 for r in selected],capsize=3,color="#306EAA")
            ax.set_xticks(range(len(selected)),[r["variant"].replace("_branch","").replace("_encoder","") for r in selected],rotation=35,ha="right",fontsize=8)
            ax.set_title(case);ax.set_ylabel("Solution RMSE (mean +/- SD)");ax.set_yscale("log")
            ax.grid(axis="y",alpha=.2)
        fig.tight_layout();fig.savefig(root/"solution_errors.png",dpi=180);fig.savefig(root/"solution_errors.svg");plt.close(fig)
    print(f"Summary: {len(rows)}/{len(manifest['jobs'])} complete: {root}",flush=True)
    return aggregates

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);summarize(p.parse_args().root)
