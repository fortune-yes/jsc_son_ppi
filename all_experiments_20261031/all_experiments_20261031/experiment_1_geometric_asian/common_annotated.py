"""Shared neural architectures and training utilities for the two SON-PPDE examples.
中文说明：文档字符串：说明当前模块、类或函数的用途和数学含义

The paper compares architecture-level implementations of PDGM, Sig-LSTM,
NRDE, and SON-PPDE under a common all-prefix regression objective.  This module
contains those common components; each experiment has its own data generator
and exact reference solution in a separate entry-point script.
"""

from __future__ import annotations  # 中文注释：启用推迟解析类型注解，兼容更清晰的类型写法

import copy  # 中文注释：导入深拷贝工具，用于保存最佳模型权重
import csv  # 中文注释：导入 CSV 写入工具
import json  # 中文注释：导入 JSON 序列化工具
import math  # 中文注释：导入标量数学函数
import random  # 中文注释：导入 Python 标准随机数模块
import time  # 中文注释：导入高精度计时工具
from dataclasses import asdict, dataclass  # 中文注释：导入后续代码需要的类型、类或函数
from pathlib import Path  # 中文注释：导入后续代码需要的类型、类或函数
from typing import Any, Iterable  # 中文注释：导入后续代码需要的类型、类或函数

import numpy as np  # 中文注释：导入 NumPy 数值数组库
import torch  # 中文注释：导入 PyTorch 张量和自动微分库
from torch import Tensor, nn  # 中文注释：导入 PyTorch 张量和自动微分库
from torch.utils.data import DataLoader, TensorDataset  # 中文注释：导入 PyTorch 张量和自动微分库


METHODS = ("PDGM", "Sig-LSTM", "NRDE", "SON-PPDE")  # 中文注释：列出命令行允许选择的四种方法


@dataclass  # 中文注释：把紧随其后的类声明为自动生成初始化方法的数据类
class TrainingConfig:  # 中文注释：保存论文训练超参数的配置数据类
    latent_dim: int  # 中文注释：路径隐状态/分支系数的维数 m
    hidden_width: int  # 中文注释：全连接隐藏层宽度 n
    batch_size: int = 64  # 中文注释：每个训练小批量包含的路径数
    baseline_epochs: int = 60  # 中文注释：三个基线模型本次实际使用的最大 epoch 数
    son_epochs: int = 80  # 中文注释：SON--PPDE 本次实际使用的最大 epoch 数
    baseline_lr: float = 1.0e-3  # 中文注释：三个基线模型的初始学习率
    son_lr: float = 2.0e-3  # 中文注释：SON--PPDE 的初始学习率
    weight_decay: float = 1.0e-5  # 中文注释：AdamW 使用的权重衰减系数
    grad_clip: float = 1.0  # 中文注释：梯度范数裁剪阈值
    patience: int = 10  # 中文注释：验证误差连续不改善时允许等待的轮数
    branch_tau: float = 0.2  # 中文注释：辅助神经 SDE 的虚拟时间长度 tau
    branch_noise_dim: int = 4  # 中文注释：辅助 Wiener 过程的维数 q
    branch_steps: int = 2  # 中文注释：Euler--Maruyama 的离散步数
    k_train: int = 1  # 中文注释：训练时使用的随机分支样本数
    k_validation: int = 4  # 中文注释：验证时平均的随机分支样本数
    k_evaluation: int = 64  # 中文注释：最终 SON--PPDE 预测平均的分支数
    seed: int = 0  # 中文注释：实验随机种子
    device: str = "cpu"  # 中文注释：运行模型的 CPU 或 GPU 设备对象


@dataclass  # 中文注释：把紧随其后的类声明为自动生成初始化方法的数据类
class Standardization:  # 中文注释：保存训练集标准化统计量的数据类
    feature_mean: np.ndarray  # 中文注释：训练集三个输入通道的均值
    feature_std: np.ndarray  # 中文注释：训练集三个输入通道的标准差
    target_mean: float  # 中文注释：训练目标的均值
    target_std: float  # 中文注释：训练目标的标准差

    def to_jsonable(self) -> dict[str, Any]:  # 中文注释：把标准化统计量转换成可写入 JSON 的普通对象
        return {  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
            "feature_mean": self.feature_mean.reshape(-1).tolist(),  # 中文注释：设置结果字典中的这一项及其对应数值
            "feature_std": self.feature_std.reshape(-1).tolist(),  # 中文注释：设置结果字典中的这一项及其对应数值
            "target_mean": self.target_mean,  # 中文注释：设置结果字典中的这一项及其对应数值
            "target_std": self.target_std,  # 中文注释：设置结果字典中的这一项及其对应数值
        }  # 中文注释：结束上一条跨多行的表达式


def set_seed(seed: int) -> None:  # 中文注释：固定 Python、NumPy 和 PyTorch 的随机种子，保证实验可复现
    random.seed(seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    np.random.seed(seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    torch.manual_seed(seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    if torch.cuda.is_available():  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        torch.cuda.manual_seed_all(seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    # These flags matter only on CUDA; keeping them here makes the behavior  # 中文注释：原代码注释，用于说明紧随其后的实现意图
    # explicit when a user selects --device cuda.  # 中文注释：原代码注释，用于说明紧随其后的实现意图
    torch.backends.cudnn.deterministic = True  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    torch.backends.cudnn.benchmark = False  # 中文注释：执行本行所写的计算、函数调用或数据结构构造


def resolve_device(requested: str) -> torch.device:  # 中文注释：检查并返回用户指定的 PyTorch 计算设备
    if requested.startswith("cuda") and not torch.cuda.is_available():  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")  # 中文注释：输入或运行状态不合法时主动抛出异常
    return torch.device(requested)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def fit_standardization(train_x: np.ndarray, train_y: np.ndarray) -> Standardization:  # 中文注释：只用训练集拟合特征和目标的均值、标准差
    feature_mean = train_x.mean(axis=(0, 1), keepdims=True)  # 中文注释：训练集三个输入通道的均值
    feature_std = train_x.std(axis=(0, 1), keepdims=True)  # 中文注释：训练集三个输入通道的标准差
    feature_std = np.where(feature_std < 1.0e-8, 1.0, feature_std)  # 中文注释：训练集三个输入通道的标准差
    target_mean = float(train_y.mean())  # 中文注释：训练目标的均值
    target_std = float(train_y.std())  # 中文注释：训练目标的标准差
    if target_std < 1.0e-8:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        target_std = 1.0  # 中文注释：训练目标的标准差
    return Standardization(feature_mean, feature_std, target_mean, target_std)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def standardize_data(  # 中文注释：使用训练集统计量标准化一个数据划分
    x: np.ndarray, y: np.ndarray, stats: Standardization  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
) -> tuple[np.ndarray, np.ndarray]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    x_scaled = (x - stats.feature_mean) / stats.feature_std  # 中文注释：按训练集均值和标准差缩放后的输入特征
    y_scaled = (y - stats.target_mean) / stats.target_std  # 中文注释：按训练集均值和标准差缩放后的回归目标
    return x_scaled.astype(np.float32), y_scaled.astype(np.float32)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def cumulative_signature_order_two(path: Tensor) -> Tensor:  # 中文注释：计算路径截至每个时刻的一阶和二阶累积签名
    """Cumulative piecewise-linear signatures through level two.
    中文说明：文档字符串：说明当前模块、类或函数的用途和数学含义

    For a d-dimensional path the returned feature dimension is d + d^2.  The
    level-two Chen update is

        S2 <- S2 + S1 (x) dx + 0.5 dx (x) dx.

    This gives 12 features for the three-channel paths in the paper.
    """

    batch, length, channels = path.shape  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    level_one = path.new_zeros(batch, channels)  # 中文注释：截至当前前缀的一阶路径签名
    level_two = path.new_zeros(batch, channels, channels)  # 中文注释：截至当前前缀的二阶路径签名
    outputs = [path.new_zeros(batch, channels + channels * channels)]  # 中文注释：保存每个时间前缀的签名或预测结果
    increments = path[:, 1:] - path[:, :-1]  # 中文注释：本批路径的随机增量
    for index in range(length - 1):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        dx = increments[:, index]  # 中文注释：计算并保存变量 dx，供后续步骤使用
        level_two = (  # 中文注释：截至当前前缀的二阶路径签名
            level_two  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            + torch.einsum("bi,bj->bij", level_one, dx)  # 中文注释：用 Einstein 求和完成批量外积或向量场乘路径增量
            + 0.5 * torch.einsum("bi,bj->bij", dx, dx)  # 中文注释：用 Einstein 求和完成批量外积或向量场乘路径增量
        )  # 中文注释：结束上一条跨多行的表达式
        level_one = level_one + dx  # 中文注释：截至当前前缀的一阶路径签名
        outputs.append(torch.cat((level_one, level_two.flatten(1)), dim=-1))  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    return torch.stack(outputs, dim=1)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


class PDGM(nn.Module):  # 中文注释：论文对比中的单向 GRU 路径泛函模型
    """Unidirectional-GRU neural functional used in the controlled benchmark."""  # 中文注释：文档字符串：说明当前模块、类或函数的用途和数学含义

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:  # 中文注释：定义函数 __init__
        super().__init__()  # 中文注释：先初始化父类 nn.Module 的内部状态
        self.gru = nn.GRU(input_dim, latent_dim, batch_first=True)  # 中文注释：创建只沿时间正向读取路径的单层 GRU
        self.norm = nn.LayerNorm(latent_dim)  # 中文注释：创建可训练的层归一化以稳定隐状态尺度
        self.readout = nn.Sequential(  # 中文注释：计算并保存变量 readout，供后续步骤使用
            nn.Linear(latent_dim, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
            nn.ELU(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            nn.Linear(hidden_width, 1),  # 中文注释：创建一个带权重和偏置的全连接线性层
        )  # 中文注释：结束上一条跨多行的表达式

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:  # 中文注释：定义该神经网络从路径输入到全前缀预测的前向传播
        del branch_samples  # 中文注释：明确丢弃本函数不需要使用的兼容参数
        hidden, _ = self.gru(path)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        return self.readout(self.norm(hidden)).squeeze(-1)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


class SigLSTM(nn.Module):  # 中文注释：二阶累积签名加 LSTM 的对比模型
    """Order-two cumulative-signature encoder followed by an LSTM."""  # 中文注释：文档字符串：说明当前模块、类或函数的用途和数学含义

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:  # 中文注释：定义函数 __init__
        super().__init__()  # 中文注释：先初始化父类 nn.Module 的内部状态
        signature_dim = input_dim + input_dim * input_dim  # 中文注释：一阶与二阶签名拼接后的特征维数 d+d^2
        self.lstm = nn.LSTM(signature_dim, latent_dim, batch_first=True)  # 中文注释：创建处理累积签名序列的单层 LSTM
        self.norm = nn.LayerNorm(latent_dim)  # 中文注释：创建可训练的层归一化以稳定隐状态尺度
        self.readout = nn.Sequential(  # 中文注释：计算并保存变量 readout，供后续步骤使用
            nn.Linear(latent_dim, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
            nn.ELU(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            nn.Linear(hidden_width, 1),  # 中文注释：创建一个带权重和偏置的全连接线性层
        )  # 中文注释：结束上一条跨多行的表达式

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:  # 中文注释：定义该神经网络从路径输入到全前缀预测的前向传播
        del branch_samples  # 中文注释：明确丢弃本函数不需要使用的兼容参数
        signature = cumulative_signature_order_two(path)  # 中文注释：计算并保存变量 signature，供后续步骤使用
        hidden, _ = self.lstm(signature)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        return self.readout(self.norm(hidden)).squeeze(-1)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


class NRDE(nn.Module):  # 中文注释：Euler 离散的神经受控微分方程模型
    """Euler-discretized neural controlled differential equation.
    中文说明：文档字符串：说明当前模块、类或函数的用途和数学含义

    The vector field has one hidden layer, matching the 10,721-parameter NRDE
    reported for the paper's (m,n)=(32,64) Ren--Tan experiment.
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_width: int) -> None:  # 中文注释：定义函数 __init__
        super().__init__()  # 中文注释：先初始化父类 nn.Module 的内部状态
        self.input_dim = input_dim  # 中文注释：输入路径的通道数量，本论文两个算例均为 3
        self.latent_dim = latent_dim  # 中文注释：路径隐状态/分支系数的维数 m
        self.initial = nn.Linear(input_dim, latent_dim)  # 中文注释：创建一个带权重和偏置的全连接线性层
        self.vector_field = nn.Sequential(  # 中文注释：计算并保存变量 vector_field，供后续步骤使用
            nn.Linear(latent_dim, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
            nn.ELU(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            nn.Linear(hidden_width, latent_dim * input_dim),  # 中文注释：创建一个带权重和偏置的全连接线性层
        )  # 中文注释：结束上一条跨多行的表达式
        self.norm = nn.LayerNorm(latent_dim)  # 中文注释：创建可训练的层归一化以稳定隐状态尺度
        self.readout = nn.Sequential(  # 中文注释：计算并保存变量 readout，供后续步骤使用
            nn.Linear(latent_dim, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
            nn.ELU(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            nn.Linear(hidden_width, 1),  # 中文注释：创建一个带权重和偏置的全连接线性层
        )  # 中文注释：结束上一条跨多行的表达式

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:  # 中文注释：定义该神经网络从路径输入到全前缀预测的前向传播
        del branch_samples  # 中文注释：明确丢弃本函数不需要使用的兼容参数
        hidden = torch.tanh(self.initial(path[:, 0]))  # 中文注释：当前时间前缀对应的神经网络隐状态
        states = [hidden]  # 中文注释：按时间顺序保存所有路径前缀的隐状态
        increments = path[:, 1:] - path[:, :-1]  # 中文注释：本批路径的随机增量
        for index in range(increments.shape[1]):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
            fields = self.vector_field(hidden).view(  # 中文注释：NRDE 在当前隐状态处输出的受控向量场
                hidden.shape[0], self.latent_dim, self.input_dim  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            )  # 中文注释：结束上一条跨多行的表达式
            hidden = hidden + torch.einsum("bmd,bd->bm", fields, increments[:, index])  # 中文注释：用 Einstein 求和完成批量外积或向量场乘路径增量
            states.append(hidden)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        all_states = torch.stack(states, dim=1)  # 中文注释：把各前缀隐状态堆叠成批量时间序列张量
        return self.readout(self.norm(all_states)).squeeze(-1)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def _three_layer_network(  # 中文注释：构造论文规定的三层全连接子网络
    input_dim: int, hidden_width: int, output_dim: int, activation: type[nn.Module]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
) -> nn.Sequential:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    return nn.Sequential(  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        nn.Linear(input_dim, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
        activation(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        nn.Linear(hidden_width, hidden_width),  # 中文注释：创建一个带权重和偏置的全连接线性层
        activation(),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        nn.Linear(hidden_width, output_dim),  # 中文注释：创建一个带权重和偏置的全连接线性层
    )  # 中文注释：结束上一条跨多行的表达式


class SONPPDE(nn.Module):  # 中文注释：GRU、神经 SDE 随机分支和 trunk 组成的 SON--PPDE 模型
    """GRU--neural-SDE branch--trunk network described in the paper."""  # 中文注释：文档字符串：说明当前模块、类或函数的用途和数学含义

    def __init__(  # 中文注释：定义函数 __init__
        self,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        input_dim: int,  # 中文注释：输入路径的通道数量，本论文两个算例均为 3
        latent_dim: int,  # 中文注释：路径隐状态/分支系数的维数 m
        hidden_width: int,  # 中文注释：全连接隐藏层宽度 n
        noise_dim: int,  # 中文注释：声明字段或参数 noise_dim 的数据类型
        branch_tau: float,  # 中文注释：辅助神经 SDE 的虚拟时间长度 tau
        branch_steps: int,  # 中文注释：Euler--Maruyama 的离散步数
    ) -> None:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        super().__init__()  # 中文注释：先初始化父类 nn.Module 的内部状态
        if branch_steps < 1:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            raise ValueError("branch_steps must be positive")  # 中文注释：输入或运行状态不合法时主动抛出异常
        self.latent_dim = latent_dim  # 中文注释：路径隐状态/分支系数的维数 m
        self.noise_dim = noise_dim  # 中文注释：计算并保存变量 noise_dim，供后续步骤使用
        self.branch_tau = branch_tau  # 中文注释：辅助神经 SDE 的虚拟时间长度 tau
        self.branch_steps = branch_steps  # 中文注释：Euler--Maruyama 的离散步数

        self.gru = nn.GRU(input_dim, latent_dim, batch_first=True)  # 中文注释：创建只沿时间正向读取路径的单层 GRU
        self.projection = nn.Linear(latent_dim, latent_dim)  # 中文注释：创建一个带权重和偏置的全连接线性层
        self.norm = nn.LayerNorm(latent_dim)  # 中文注释：创建可训练的层归一化以稳定隐状态尺度
        self.initial = nn.Linear(latent_dim, latent_dim)  # 中文注释：创建一个带权重和偏置的全连接线性层
        self.drift = _three_layer_network(latent_dim, hidden_width, latent_dim, nn.ELU)  # 中文注释：风险中性对数价格漂移 r-sigma^2/2
        self.diffusion = _three_layer_network(  # 中文注释：神经 SDE 扩散网络输出的 m×q 矩阵
            latent_dim, hidden_width, latent_dim * noise_dim, nn.ELU  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式
        self.branch_readout = nn.Linear(latent_dim, latent_dim)  # 中文注释：创建一个带权重和偏置的全连接线性层
        self.trunk = _three_layer_network(1, hidden_width, latent_dim, nn.SiLU)  # 中文注释：以当前路径端点为查询值产生的 trunk 系数向量

    def _one_branch_path(self, initial: Tensor) -> Tensor:  # 中文注释：用 Euler--Maruyama 模拟一条辅助神经 SDE 分支
        state = initial  # 中文注释：Euler--Maruyama 当前步的随机分支状态 H
        step_size = self.branch_tau / self.branch_steps  # 中文注释：辅助神经 SDE 每个离散步的长度 tau/N_br
        noise_scale = math.sqrt(step_size)  # 中文注释：Wiener 增量标准差 sqrt(Delta s)
        for _ in range(self.branch_steps):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
            drift = self.drift(state)  # 中文注释：风险中性对数价格漂移 r-sigma^2/2
            diffusion = self.diffusion(state).view(  # 中文注释：神经 SDE 扩散网络输出的 m×q 矩阵
                state.shape[0], self.latent_dim, self.noise_dim  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            )  # 中文注释：结束上一条跨多行的表达式
            noise = torch.randn(  # 中文注释：生成独立标准正态随机数来构造 Wiener 增量
                state.shape[0], self.noise_dim, device=state.device, dtype=state.dtype  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            ) * noise_scale  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            stochastic_increment = torch.bmm(diffusion, noise.unsqueeze(-1)).squeeze(-1)  # 中文注释：扩散矩阵乘 Wiener 增量得到的随机状态改变量
            state = state + drift * step_size + stochastic_increment  # 中文注释：Euler--Maruyama 当前步的随机分支状态 H
        return self.branch_readout(state)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者

    def forward(self, path: Tensor, branch_samples: int = 1) -> Tensor:  # 中文注释：定义该神经网络从路径输入到全前缀预测的前向传播
        if branch_samples < 1:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            raise ValueError("branch_samples must be positive")  # 中文注释：输入或运行状态不合法时主动抛出异常
        encoded, _ = self.gru(path)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        encoded = self.norm(self.projection(encoded))  # 中文注释：GRU 对每一个路径前缀产生的非预见隐表示
        batch, length, _ = encoded.shape  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        initial = torch.tanh(self.initial(encoded.reshape(batch * length, -1)))  # 中文注释：由编码结果映射得到的辅助神经 SDE 初始状态
        # The trunk query is the endpoint channel of the same stopped path.  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        # Channel 1 is S_t in this Experiment 1. Ren-Tan is Experiment 2 in a separate engine.  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        trunk = self.trunk(path[:, :, 1:2].reshape(batch * length, 1))  # 中文注释：以当前路径端点为查询值产生的 trunk 系数向量

        total = initial.new_zeros(batch * length)  # 中文注释：累计多个随机分支的 branch--trunk 内积
        # Sampling sequentially avoids allocating K copies of the m*q diffusion  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        # tensor.  It makes K=64 evaluation safe on ordinary CPU machines.  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        for _ in range(branch_samples):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
            branch = self._one_branch_path(initial)  # 中文注释：一条辅助神经 SDE 产生的分支系数向量
            total = total + torch.sum(branch * trunk, dim=-1)  # 中文注释：累计多个随机分支的 branch--trunk 内积
        return (total / branch_samples).view(batch, length)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def build_model(name: str, input_dim: int, config: TrainingConfig) -> nn.Module:  # 中文注释：根据方法名称创建对应的神经网络
    if name == "PDGM":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        return PDGM(input_dim, config.latent_dim, config.hidden_width)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
    if name == "Sig-LSTM":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        return SigLSTM(input_dim, config.latent_dim, config.hidden_width)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
    if name == "NRDE":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        return NRDE(input_dim, config.latent_dim, config.hidden_width)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
    if name == "SON-PPDE":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        return SONPPDE(  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
            input_dim,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.latent_dim,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.hidden_width,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.branch_noise_dim,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.branch_tau,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.branch_steps,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        )  # 中文注释：结束上一条跨多行的表达式
    raise ValueError(f"Unknown method {name!r}; choose from {METHODS}.")  # 中文注释：输入或运行状态不合法时主动抛出异常


def count_parameters(model: nn.Module) -> int:  # 中文注释：统计模型中需要训练的参数总数
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def _make_loader(  # 中文注释：把 NumPy 数组封装成可迭代的小批量 DataLoader
    x: np.ndarray,  # 中文注释：Ren--Tan 状态路径数组
    y: np.ndarray,  # 中文注释：声明字段或参数 y 的数据类型
    batch_size: int,  # 中文注释：每个训练小批量包含的路径数
    shuffle: bool,  # 中文注释：声明字段或参数 shuffle 的数据类型
    seed: int,  # 中文注释：实验随机种子
) -> DataLoader:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))  # 中文注释：由输入特征和标签组成的 PyTorch 数据集
    generator = torch.Generator().manual_seed(seed)  # 中文注释：控制 DataLoader 洗牌顺序的独立随机生成器
    return DataLoader(  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        dataset,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        batch_size=batch_size,  # 中文注释：每个训练小批量包含的路径数
        shuffle=shuffle,  # 中文注释：计算并保存变量 shuffle，供后续步骤使用
        generator=generator if shuffle else None,  # 中文注释：控制 DataLoader 洗牌顺序的独立随机生成器
        num_workers=0,  # 中文注释：计算并保存变量 num_workers，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式


@torch.no_grad()  # 中文注释：关闭梯度记录，降低验证和预测阶段的内存开销
def mean_squared_error(  # 中文注释：在指定数据集上计算平均平方误差
    model: nn.Module,  # 中文注释：当前正在构建、训练或评估的神经网络
    loader: DataLoader,  # 中文注释：声明字段或参数 loader 的数据类型
    device: torch.device,  # 中文注释：运行模型的 CPU 或 GPU 设备对象
    branch_samples: int,  # 中文注释：声明字段或参数 branch_samples 的数据类型
) -> float:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    model.eval()  # 中文注释：将模型切换到验证/预测模式
    squared_error = 0.0  # 中文注释：累计整个数据集上的平方误差之和
    count = 0  # 中文注释：累计已经评估的标量标签数量
    for features, targets in loader:  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        features = features.to(device)  # 中文注释：送入网络的三通道全前缀特征
        targets = targets.to(device)  # 中文注释：每个路径前缀对应的精确回归标签
        predictions = model(features, branch_samples=branch_samples)  # 中文注释：神经网络给出的预测值
        squared_error += torch.sum((predictions - targets) ** 2).item()  # 中文注释：累加这一批预测与标签的平方误差
        count += targets.numel()  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    return squared_error / count  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def train_one_method(  # 中文注释：训练一种方法、执行验证早停并恢复最佳权重
    name: str,  # 中文注释：声明字段或参数 name 的数据类型
    model: nn.Module,  # 中文注释：当前正在构建、训练或评估的神经网络
    train_loader: DataLoader,  # 中文注释：声明字段或参数 train_loader 的数据类型
    validation_loader: DataLoader,  # 中文注释：声明字段或参数 validation_loader 的数据类型
    config: TrainingConfig,  # 中文注释：当前实验的完整训练配置
    device: torch.device,  # 中文注释：运行模型的 CPU 或 GPU 设备对象
) -> tuple[list[dict[str, float]], int, float]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    is_son = name == "SON-PPDE"  # 中文注释：标记当前模型是否为需要随机分支采样的 SON--PPDE
    max_epochs = config.son_epochs if is_son else config.baseline_epochs  # 中文注释：当前方法允许训练的最大轮数
    learning_rate = config.son_lr if is_son else config.baseline_lr  # 中文注释：当前方法采用的初始学习率
    validation_samples = config.k_validation if is_son else 1  # 中文注释：验证时每个输入平均的随机分支数量

    optimizer = torch.optim.AdamW(  # 中文注释：用于更新网络权重的 AdamW 优化器
        model.parameters(), lr=learning_rate, weight_decay=config.weight_decay  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)  # 中文注释：按余弦规律衰减学习率的调度器
    model.to(device)  # 中文注释：把模型参数移动到指定 CPU 或 GPU 设备
    best_state = copy.deepcopy(model.state_dict())  # 中文注释：深拷贝张量，防止后续训练覆盖最佳权重
    best_validation = math.inf  # 中文注释：迄今观察到的最低验证均方误差
    best_epoch = 0  # 中文注释：最低验证误差对应的训练轮数
    epochs_without_improvement = 0  # 中文注释：验证误差连续未改善的轮数计数器
    history: list[dict[str, float]] = []  # 中文注释：逐轮保存的训练和验证损失记录
    started = time.perf_counter()  # 中文注释：记录训练开始的高精度计时点

    for epoch in range(1, max_epochs + 1):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        model.train()  # 中文注释：将模型切换到训练模式
        total_squared_error = 0.0  # 中文注释：累计本轮所有小批量的平方误差
        total_values = 0  # 中文注释：累计本轮处理的标量标签总数
        for features, targets in train_loader:  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
            features = features.to(device)  # 中文注释：送入网络的三通道全前缀特征
            targets = targets.to(device)  # 中文注释：每个路径前缀对应的精确回归标签
            optimizer.zero_grad(set_to_none=True)  # 中文注释：清空上一小批量遗留的参数梯度
            predictions = model(  # 中文注释：神经网络给出的预测值
                features, branch_samples=config.k_train if is_son else 1  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            )  # 中文注释：结束上一条跨多行的表达式
            loss = torch.mean((predictions - targets) ** 2)  # 中文注释：计算当前小批量的平均平方损失
            loss.backward()  # 中文注释：通过自动微分反向传播当前损失
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)  # 中文注释：裁剪梯度范数，防止训练时梯度爆炸
            optimizer.step()  # 中文注释：根据当前梯度更新所有可训练参数
            total_squared_error += loss.item() * targets.numel()  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            total_values += targets.numel()  # 中文注释：执行本行所写的计算、函数调用或数据结构构造

        train_loss = total_squared_error / total_values  # 中文注释：当前 epoch 在完整训练集上的平均平方误差
        validation_loss = mean_squared_error(  # 中文注释：当前 epoch 在验证集上的平均平方误差
            model, validation_loader, device, validation_samples  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式
        history.append(  # 中文注释：开始调用该函数，并在后续各行继续传入参数
            {  # 中文注释：开始书写一个跨多行的表达式
                "epoch": float(epoch),  # 中文注释：设置结果字典中的这一项及其对应数值
                "train_mse": train_loss,  # 中文注释：设置结果字典中的这一项及其对应数值
                "validation_mse": validation_loss,  # 中文注释：设置结果字典中的这一项及其对应数值
                "learning_rate": optimizer.param_groups[0]["lr"],  # 中文注释：设置结果字典中的这一项及其对应数值
            }  # 中文注释：结束上一条跨多行的表达式
        )  # 中文注释：结束上一条跨多行的表达式

        if validation_loss < best_validation:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            best_validation = validation_loss  # 中文注释：迄今观察到的最低验证均方误差
            best_epoch = epoch  # 中文注释：最低验证误差对应的训练轮数
            best_state = copy.deepcopy(model.state_dict())  # 中文注释：深拷贝张量，防止后续训练覆盖最佳权重
            epochs_without_improvement = 0  # 中文注释：验证误差连续未改善的轮数计数器
        else:  # 中文注释：处理前述条件均不成立的情况
            epochs_without_improvement += 1  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        scheduler.step()  # 中文注释：完成一轮训练后更新下一轮学习率
        if epochs_without_improvement >= config.patience:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            break  # 中文注释：满足早停条件后立即退出当前循环

    elapsed = time.perf_counter() - started  # 中文注释：模型训练消耗的墙钟时间（秒）
    model.load_state_dict(best_state)  # 中文注释：恢复验证误差最低时保存的模型权重
    return history, best_epoch, elapsed  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


@torch.no_grad()  # 中文注释：关闭梯度记录，降低验证和预测阶段的内存开销
def predict(  # 中文注释：分批产生整个数据集的全前缀预测
    model: nn.Module,  # 中文注释：当前正在构建、训练或评估的神经网络
    x: np.ndarray,  # 中文注释：Ren--Tan 状态路径数组
    batch_size: int,  # 中文注释：每个训练小批量包含的路径数
    device: torch.device,  # 中文注释：运行模型的 CPU 或 GPU 设备对象
    branch_samples: int,  # 中文注释：声明字段或参数 branch_samples 的数据类型
) -> np.ndarray:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    model.eval()  # 中文注释：将模型切换到验证/预测模式
    dummy = np.zeros(x.shape[:2], dtype=np.float32)  # 中文注释：构造仅为复用 DataLoader 所需的占位标签数组
    loader = _make_loader(x, dummy, batch_size, False, 0)  # 中文注释：计算并保存变量 loader，供后续步骤使用
    predictions: list[np.ndarray] = []  # 中文注释：神经网络给出的预测值
    for features, _ in loader:  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        values = model(features.to(device), branch_samples=branch_samples)  # 中文注释：计算得到的全前缀期权价格
        predictions.append(values.cpu().numpy())  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    return np.concatenate(predictions, axis=0)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def prediction_metrics(  # 中文注释：计算论文采用的 MAE、RMSE、终值和初值误差
    predictions: np.ndarray,  # 中文注释：神经网络给出的预测值
    references: np.ndarray,  # 中文注释：声明字段或参数 references 的数据类型
    initial_reference: float,  # 中文注释：当前标签模式下用于计算初值误差的参考价格
) -> dict[str, float]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    error = predictions - references  # 中文注释：预测值减去精确参考值的误差
    initial_prediction = float(predictions[:, 0].mean())  # 中文注释：所有测试路径零时刻预测的平均值
    return {  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        "all_prefix_mae": float(np.mean(np.abs(error))),  # 中文注释：设置结果字典中的这一项及其对应数值
        "all_prefix_rmse": float(np.sqrt(np.mean(error**2))),  # 中文注释：设置结果字典中的这一项及其对应数值
        "terminal_mae": float(np.mean(np.abs(error[:, -1]))),  # 中文注释：设置结果字典中的这一项及其对应数值
        "initial_prediction": initial_prediction,  # 中文注释：设置结果字典中的这一项及其对应数值
        "initial_absolute_error": abs(initial_prediction - initial_reference),  # 中文注释：设置结果字典中的这一项及其对应数值
        "initial_relative_error": abs(initial_prediction - initial_reference)  # 中文注释：设置结果字典中的这一项及其对应数值
        / max(abs(initial_reference), 1.0e-15),  # 中文注释：这是上一条多行表达式中的一个参数或计算项
    }  # 中文注释：结束上一条跨多行的表达式


def parse_methods(raw: str) -> list[str]:  # 中文注释：解析命令行给出的模型名称列表
    if raw.strip().lower() == "all":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        return list(METHODS)  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
    aliases = {method.lower(): method for method in METHODS}  # 中文注释：从小写方法名映射到标准显示名称的字典
    selected: list[str] = []  # 中文注释：用户最终选择运行的方法列表
    for item in raw.split(","):  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        key = item.strip().lower()  # 中文注释：计算并保存变量 key，供后续步骤使用
        if key not in aliases:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            raise ValueError(f"Unknown method {item!r}; choose from {METHODS} or 'all'.")  # 中文注释：输入或运行状态不合法时主动抛出异常
        canonical = aliases[key]  # 中文注释：当前方法名称对应的标准大小写写法
        if canonical not in selected:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            selected.append(canonical)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    if not selected:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        raise ValueError("At least one method must be selected.")  # 中文注释：输入或运行状态不合法时主动抛出异常
    return selected  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def run_benchmark(  # 中文注释：执行完整的标准化、训练、评估和结果落盘流程
    *,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
    experiment_name: str,  # 中文注释：声明字段或参数 experiment_name 的数据类型
    raw_data: dict[str, tuple[np.ndarray, np.ndarray]],  # 中文注释：这是上一条多行表达式中的一个参数或计算项
    config: TrainingConfig,  # 中文注释：当前实验的完整训练配置
    methods: Iterable[str],  # 中文注释：声明字段或参数 methods 的数据类型
    output_directory: Path,  # 中文注释：声明字段或参数 output_directory 的数据类型
    initial_reference: float,  # 中文注释：当前标签模式下用于计算初值误差的参考价格
    metadata: dict[str, Any],  # 中文注释：这是上一条多行表达式中的一个参数或计算项
) -> dict[str, Any]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    output_directory.mkdir(parents=True, exist_ok=True)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    methods = list(methods)  # 中文注释：计算并保存变量 methods，供后续步骤使用
    set_seed(config.seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造

    stats = fit_standardization(*raw_data["train"])  # 中文注释：仅由训练集拟合得到的标准化统计量
    scaled_data = {  # 中文注释：使用相同训练集统计量缩放后的三个数据划分
        split: standardize_data(features, targets, stats)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        for split, (features, targets) in raw_data.items()  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
    }  # 中文注释：结束上一条跨多行的表达式
    train_x, train_y = scaled_data["train"]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    validation_x, validation_y = scaled_data["validation"]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    test_x, _ = scaled_data["test"]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    test_references = raw_data["test"][1]  # 中文注释：计算并保存变量 test_references，供后续步骤使用
    device = resolve_device(config.device)  # 中文注释：运行模型的 CPU 或 GPU 设备对象

    summary: dict[str, Any] = {  # 中文注释：最终写入 results.json 的完整结果字典
        "experiment": experiment_name,  # 中文注释：设置结果字典中的这一项及其对应数值
        "training_config": asdict(config),  # 中文注释：设置结果字典中的这一项及其对应数值
        "standardization": stats.to_jsonable(),  # 中文注释：设置结果字典中的这一项及其对应数值
        "metadata": metadata,  # 中文注释：设置结果字典中的这一项及其对应数值
        "results": {},  # 中文注释：设置结果字典中的这一项及其对应数值
    }  # 中文注释：结束上一条跨多行的表达式
    all_histories: list[dict[str, Any]] = []  # 中文注释：汇总所有方法逐 epoch 损失的行列表

    for name in methods:  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
        # Resetting every architecture to the documented seed makes a separate  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        # --methods run reproduce that architecture's full-benchmark run.  # 中文注释：原代码注释，用于说明紧随其后的实现意图
        set_seed(config.seed)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        model = build_model(name, train_x.shape[-1], config)  # 中文注释：当前正在构建、训练或评估的神经网络
        train_loader = _make_loader(  # 中文注释：计算并保存变量 train_loader，供后续步骤使用
            train_x, train_y, config.batch_size, True, config.seed  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式
        validation_loader = _make_loader(  # 中文注释：计算并保存变量 validation_loader，供后续步骤使用
            validation_x, validation_y, config.batch_size, False, config.seed  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式
        history, best_epoch, elapsed = train_one_method(  # 中文注释：开始调用该函数，并在后续各行继续传入参数
            name, model, train_loader, validation_loader, config, device  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式
        evaluation_samples = config.k_evaluation if name == "SON-PPDE" else 1  # 中文注释：最终测试时采用的随机分支平均数量
        prediction_scaled = predict(  # 中文注释：仍处于标准化目标尺度上的网络预测
            model,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            test_x,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            config.batch_size,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            device,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            evaluation_samples,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        )  # 中文注释：结束上一条跨多行的表达式
        predictions = prediction_scaled * stats.target_std + stats.target_mean  # 中文注释：神经网络给出的预测值
        metrics = prediction_metrics(predictions, test_references, initial_reference)  # 中文注释：当前方法按论文定义计算出的各项测试指标
        metrics.update(  # 中文注释：开始调用该函数，并在后续各行继续传入参数
            {  # 中文注释：开始书写一个跨多行的表达式
                "parameters": count_parameters(model),  # 中文注释：设置结果字典中的这一项及其对应数值
                "best_epoch": best_epoch,  # 中文注释：设置结果字典中的这一项及其对应数值
                "epochs_run": len(history),  # 中文注释：设置结果字典中的这一项及其对应数值
                "training_seconds": elapsed,  # 中文注释：设置结果字典中的这一项及其对应数值
            }  # 中文注释：结束上一条跨多行的表达式
        )  # 中文注释：结束上一条跨多行的表达式
        summary["results"][name] = metrics  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        for row in history:  # 中文注释：遍历指定序列，并对每个元素执行下面缩进代码
            all_histories.append({"method": name, **row})  # 中文注释：执行本行所写的计算、函数调用或数据结构构造

        print(  # 中文注释：把当前模型的主要评估结果打印到终端
            f"{name:9s} | RMSE={metrics['all_prefix_rmse']:.6e} "  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            f"MAE={metrics['all_prefix_mae']:.6e} "  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            f"terminal={metrics['terminal_mae']:.6e} "  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
            f"params={metrics['parameters']:,} epoch={best_epoch}"  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )  # 中文注释：结束上一条跨多行的表达式

    with (output_directory / "results.json").open("w", encoding="utf-8") as stream:  # 中文注释：通过上下文管理器安全地打开和关闭资源
        json.dump(summary, stream, ensure_ascii=False, indent=2)  # 中文注释：把完整实验结果以带缩进的 JSON 格式写入文件
    with (output_directory / "history.csv").open(  # 中文注释：通过上下文管理器安全地打开和关闭资源
        "w", encoding="utf-8", newline=""  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    ) as stream:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        writer = csv.DictWriter(  # 中文注释：计算并保存变量 writer，供后续步骤使用
            stream,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            fieldnames=(  # 中文注释：计算并保存变量 fieldnames，供后续步骤使用
                "method",  # 中文注释：这是上一条多行表达式中的一个参数或计算项
                "epoch",  # 中文注释：这是上一条多行表达式中的一个参数或计算项
                "train_mse",  # 中文注释：这是上一条多行表达式中的一个参数或计算项
                "validation_mse",  # 中文注释：这是上一条多行表达式中的一个参数或计算项
                "learning_rate",  # 中文注释：这是上一条多行表达式中的一个参数或计算项
            ),  # 中文注释：结束上一条跨多行的表达式
        )  # 中文注释：结束上一条跨多行的表达式
        writer.writeheader()  # 中文注释：写入训练历史 CSV 的表头
        writer.writerows(all_histories)  # 中文注释：把所有模型的逐轮训练历史写入 CSV
    return summary  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
