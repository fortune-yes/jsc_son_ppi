# 实验二：非线性 Ren–Tan 制造解 PPDE

当前正式入口只使用 `rt51`，不运行旧 Asian 残差算例或其他历史方程。

```powershell
python run.py --stage smoke --output-dir reproduction/check
python run.py --stage main --dry-run
python run.py --stage main --output-dir reproduction/main
python run.py --stage time --output-dir reproduction/time
```

主实验四方法 × 五种子，5120 updates，40 步，2048/512/1024 路径。SON 单层 GRU=32、width=64、q=4、K=1/4/64，SiLU 分支；lr=0.001，终端权重 10，垂直扰动 0.01。训练不使用内点解析解，检查点按验证残差 MSE + 10×终端 MSE 选择。

`time` 使用 20 步、1024/256/512 路径、每模型 10 秒，单核心串行并固定随机顺序。新复现包含论文的四方法；原历史调度曾同时包含其他算例和控制组，因此不能要求新耗时或等时指标逐位一致。计时不得与实验一的监督训练混比。

`results/son_main/rt51/updates/full/` 和 `results/main_final/rt51/` 为历史主实验，`results/son_walltime_final/rt51/walltime/full/` 和 `results/walltime_final/rt51/` 为历史等时实验。共 40 个历史结果目录，均保留五个种子与对应 `checkpoint.pt`、`predictions.npz`、`result.json` 和历史记录。

`code/engine/` 保持原包字节，以匹配历史权重的源码哈希。内部注释、通用 CLI 中的旧编号和其他方程名称仅属原始实现，不代表新版论文编号；请使用新的 `run.py`。共享 Asian/robust 模块为导入与哈希依赖，不能直接当作新版实验一入口。

关键实现：`common.py`（SON）、`solver.py`（残差训练）、`problems.py`（方程和精确网格采样）、`residual_operators.py`（Dupire 差分）、`published_baselines.py` 与 `run_published_baselines.py`（基线及训练）。Ren–Tan 源项按 cos(x+y) 直接代入定义，保留原稿对印刷源项符号不一致的说明。

重载 NRDE 示例（从本目录运行）：

```powershell
python code/engine/infer_published_baselines.py results/main_final/rt51/nrde/residual_adapted/updates/seed_0/checkpoint.pt --test-split --output reproduction/nrde_seed0.npy
```

新运行只写 `reproduction/` 或明确指定的空目录，不会覆盖历史记录。
