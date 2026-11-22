# 合并实验目录（2026-10-31）

本目录是复制件，原目录 `experiment_1_geometric_asian/`、`experiment_2_ren_tan/`、`tuning_asian_10s_20261031/` 未改动。

| 子目录 | 内容 |
|---|---|
| `experiment_1_geometric_asian/` | 亚式期权监督实验源码与入口（按 epoch 训练，无 10 秒预算） |
| `experiment_1_geometric_asian_10s_tuning/` | 亚式 10 秒预算的 **最新** 结果：SON 调参（stage1–4、final）与 PDGM / Sig-LSTM / NRDE 同设置对比（`baselines_matched_20261031/`） |
| `experiment_2_ren_tan/` | Ren–Tan 实验源码、引擎和历史结果（含 Ren–Tan 的 10 秒 `walltime_final`、`son_walltime_final`） |

## 亚式 10 秒结果以哪份为准

以 `experiment_1_geometric_asian_10s_tuning/` 为准，汇总表为其中的 `summary_four_methods_10s.csv`。旧版亚式 10 秒数字（SON 0.00502、NRDE 等）只存在于 `provenance/original_overleaf_data/raw_metrics.csv`，不在本目录内。该文件里的旧亚式 10 秒行没有被删除。

## 说明

- 本目录没有复制 `overleaf/` 和 `provenance/`，论文构建脚本仍读原位置。
- `experiment_2_ren_tan` 的 Ren–Tan 10 秒结果没有改动。
