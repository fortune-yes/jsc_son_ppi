# 亚式 10 秒：PDGM / Sig-LSTM / NRDE 与调参后 SON 的同设置对比（2026-10-31）

## 1. 设置

- SON 最终配置读自 `../final/manifest.json`（候选 `tuned`）：lr 0.006，终端权重 100，批大小 64，`k_train=1`，`validate_every=100`。
- 共用：`data_seed=20261002`，20 步，训练/验证/测试 1024/256/512 条路径，10 秒墙钟，float64，单线程 CPU，固定到同一核，串行，种子 201–205，任务顺序用 `order_seed=94385` 打乱。测试集 SHA-256 与 SON 相同（`a56a822d…`）。
- 入口：`run_published_baselines.run_one`（原样调用，未修改）。PDGM 用 galerkin，Sig-LSTM 和 NRDE 用 residual_adapted，损失均为"残差² + 终端权重 × 终端²"，与 SON 同形。
- RMSE：同一个 `evaluate` 函数，全部前缀、全部路径，对解析价格；测试集只在每次运行结束时算一次。
- 计时：超时检查在每次更新开头，验证和 `history.json` 写入计入；初始化、测试评估、checkpoint 保存不计入。与 SON 相同。

## 2. 两组配置（运行前就已固定，共 30 次运行，无调参）

- `matched`：用 SON 的 lr 0.006、终端权重 100、batch 64、validate_every 100。
- `own_defaults`：基线自带的 lr 0.001、终端权重 10（batch 64、validate_every 100 与 SON 相同）。

## 3. 不能直接共用的设置

| SON 设置 | 基线情况 |
|---|---|
| `k_train`、`k_test`（随机分支样本数） | 基线没有随机分支，`solver_config` 里固定为 1，无对应参数 |
| GRU 编码器、神经 SDE 分支、trunk | 各自结构：PDGM 为 LSTM+前馈，Sig-LSTM 为签名+LSTM，NRDE 为对数签名+RK4。只沿用 hidden=32、width=64 |
| SON 的 `latent=32, noise_dim, branch_steps` | 无对应含义 |
| 参数量 | PDGM 11265，Sig-LSTM 22145，NRDE 85537，SON 36096 |

学习率调度（余弦衰减到 0.1×）、AdamW、梯度裁剪两边相同，都由 `optimizer="controlled"` 给出。

## 4. 结果（测试 RMSE，seed 201–205）

见 `../summary_four_methods_10s.csv`；逐 seed 数据见 `baseline_runs.csv`。

| 方法 | 配置 | 测试 RMSE 均值 ± 标准差 | 更新数 | 最长耗时 (s) |
|---|---|---|---|---|
| SON | 调参后 | **0.00412 ± 0.00065** | 351–395 | 10.02 |
| SON | 默认超参（对照） | 0.00503 ± 0.00043 | 350–368 | 10.03 |
| NRDE | SON 的 lr/tw | 0.00873 ± 0.00077 | 100–109 | 10.33 |
| NRDE | 自带默认 | 0.01023 ± 0.00118 | 100–109 | 10.21 |
| PDGM | SON 的 lr/tw | 0.02061 ± 0.00315 | 534–562 | 10.02 |
| PDGM | 自带默认 | 0.02061 ± 0.00084 | 540–561 | 10.02 |
| Sig-LSTM | SON 的 lr/tw | 0.02082 ± 0.00109 | 254–264 | 10.02 |
| Sig-LSTM | 自带默认 | 0.02425 ± 0.00094 | 241–272 | 10.05 |

PDGM 两组均值相同到五位小数，是巧合，逐 seed 值不同。

## 5. 异常与限制

- 30 次运行全部完成，无失败。唯一超过 0.25 秒的超时：`matched` NRDE seed 204，实际 10.33 秒（超 0.33 秒）。NRDE 每次更新约 0.1 秒，超时原因我没有单独核查。该结果保留未剔除。NRDE 每次运行只有约 100 次更新，其他方法为 250–560 次。
- 只有 SON 经过调参；基线只试了两组固定配置，没有各自调参。基线的排名不能理解为其"最优"表现。
- 基线结果没有用测试集选配置。`matched` 与 `own_defaults` 都是事先固定，表中两组全部列出。
- 所有方法共用同一份数据（`data_seed=20261002`），种子只改变初始化和采样，测试集抽样误差没有被平均掉。
- 更新数反映的是每次更新的单位成本。NRDE 的签名计算在 CPU 上较慢，10 秒预算对它不利。

## 6. 文件

`run_baselines_matched.py`（脚本）、`manifest.json`（配置和源码哈希）、`execution.json`、`baselines.log`、`baselines.err`（空）、`baseline_runs.csv`、`baseline_summary.csv`、`runs/<配置>/<方法>/seed_*/`（`result.json`、`history.json`、`checkpoint.pt`、`predictions.npz`）。

源码 SHA-256：引擎 `9a3d0992…7054`，脚本 `c1dbf493…3b26`。
