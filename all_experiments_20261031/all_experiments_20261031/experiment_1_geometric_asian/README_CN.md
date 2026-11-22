# 实验一：几何亚式期权

入口为 `run.py`，核心为 `geometric_asian_four_methods.py`、`common.py`；同名 `_annotated.py` 为中文逐行注释版。原始源码另存于交付根目录的 `provenance/original_asian_source/`。当前可读副本只更新实验编号、公式引用和来源说明，不修改模型或训练运算。

```powershell
python run.py --quick --output-dir runs/smoke
python run.py --seed 0 --target-mode continuous --output-dir runs/main
```

默认 1 个 CPU tensor 线程；可用 `--threads` 改变本机执行资源。正式协议：30 步，1536/384/512 条路径，batch=64；基线最多 60 epochs、lr=0.001，SON 最多 80 epochs、lr=0.002；patience=10，AdamW，cosine；单层 GRU=64，width=128，q=8，K=1/4/64。分支 ELU、trunk SiLU。训练与检查点选择使用全前缀解析价格 MSE，特征与目标归一化仅使用训练集。

`continuous` 是旧 PDF 的标签方式：将连续条件价格公式应用于梯形近似的历史积分。`trapezoidal` 是源码另有的网格一致对照，不是论文表 2 的协议。

`PDGM` 是该历史源码中的 GRU 架构探针；`NRDE` 为 Euler 神经受控微分方程。这与实验二的文献结构实现不同。源码实数参数量：PDGM 21825、Sig-LSTM 28545、NRDE 41921、SON 174848。PDF 报告 NRDE 58817、SON 174850，因此不能保证该源码精确重现旧表。没有旧亚式权重或逐路径预测可供重载核验。

新运行产生 `results.json` 与 `history.csv`；原始训练代码不保存模型权重。旧表在 `overleaf/data/asian_pdf_reported.csv`，不会被新运行覆盖。小规模 smoke 不是论文结果。查看新版正文与审计可了解旧表来源限制。
