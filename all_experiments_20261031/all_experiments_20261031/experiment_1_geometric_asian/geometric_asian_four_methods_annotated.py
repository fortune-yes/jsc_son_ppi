"""Experiment 1: supervised geometric-Asian architecture benchmark.
中文说明：文档字符串：说明当前模块、类或函数的用途和数学含义

This is the supplied runnable source; an exact match to the historical
PDF table is not established (see README_GEOMETRIC_ASIAN.md).  It simulates Black--Scholes paths, constructs exact conditional price
labels at every prefix, and compares PDGM, Sig-LSTM, NRDE, and SON-PPDE.
"""

from __future__ import annotations  # 中文注释：启用推迟解析类型注解，兼容更清晰的类型写法

import argparse  # 中文注释：导入命令行参数解析工具
import math  # 中文注释：导入标量数学函数
from pathlib import Path  # 中文注释：导入后续代码需要的类型、类或函数
from typing import Any, Literal  # 中文注释：导入后续代码需要的类型、类或函数

import numpy as np  # 中文注释：导入 NumPy 数值数组库
import torch  # 中文注释：导入 PyTorch 张量和自动微分库

from common import TrainingConfig, parse_methods, run_benchmark  # 中文注释：从公共模块导入网络、训练配置和实验执行函数


R = 0.05  # 中文注释：Black--Scholes 无风险利率 r
SIGMA = 0.2  # 中文注释：Black--Scholes 波动率 sigma
T = 1.0  # 中文注释：到期时间 T
STRIKE = 1.0  # 中文注释：期权执行价 K
S0 = 1.0  # 中文注释：股票初始价格


def normal_cdf(values: np.ndarray) -> np.ndarray:  # 中文注释：计算标准正态分布的累积分布函数
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float64))  # 中文注释：把 NumPy 数组转换成 float64 PyTorch 张量
    return torch.special.ndtr(tensor).numpy()  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def conditional_geometric_asian_price(  # 中文注释：计算每个路径前缀对应的几何亚式期权条件价格
    times: np.ndarray,  # 中文注释：从 0 到 T 的均匀时间网格
    spot: np.ndarray,  # 中文注释：所有时刻的股票价格 S
    observed_log_integral: np.ndarray,  # 中文注释：声明字段或参数 observed_log_integral 的数据类型
    *,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
    number_of_steps: int,  # 中文注释：当前实验采用的时间步数
    target_mode: Literal["continuous", "trapezoidal"] = "continuous",  # 中文注释：计算并保存变量 target_mode，供后续步骤使用
    r: float = R,  # 中文注释：计算并保存变量 r，供后续步骤使用
    sigma: float = SIGMA,  # 中文注释：计算并保存变量 sigma，供后续步骤使用
    maturity: float = T,  # 中文注释：计算并保存变量 maturity，供后续步骤使用
    strike: float = STRIKE,  # 中文注释：计算并保存变量 strike，供后续步骤使用
) -> np.ndarray:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    """Exact lognormal conditional value at all observed prefixes.
    中文说明：文档字符串：说明当前模块、类或函数的用途和数学含义

    ``continuous`` uses the conditional-price formula in the manuscript.  ``trapezoidal``
    replaces the remaining-integral variance by its exact grid counterpart,
    making the labels exactly consistent with the trapezoidal terminal payoff.
    Both modes have the same conditional mean.
    """

    times = np.broadcast_to(times, spot.shape)  # 中文注释：把同一时间网格广播到所有样本路径
    delta = maturity - times  # 中文注释：当前时刻到到期日的剩余时间
    safe_spot = np.maximum(spot, np.finfo(np.float64).tiny)  # 中文注释：把价格截在最小正浮点数以上，避免 log(0)
    mean_log_average = (  # 中文注释：条件终端对数几何平均的均值
        observed_log_integral  # 中文注释：加入截至当前时刻已经确定的对数价格积分
        + delta * np.log(safe_spot)  # 中文注释：加入未来积分均值中的当前 log(S_t)×剩余时间项
        + 0.5 * (r - 0.5 * sigma**2) * delta**2  # 中文注释：加入风险中性漂移对未来积分均值的贡献
    ) / maturity  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    if target_mode == "continuous":  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        variance = sigma**2 * delta**3 / (3.0 * maturity**2)  # 中文注释：条件终端对数几何平均的方差
    elif target_mode == "trapezoidal":  # 中文注释：在前一条件不成立时继续判断这个条件
        dt = maturity / number_of_steps  # 中文注释：均匀时间网格的步长
        variance = sigma**2 * (  # 中文注释：条件终端对数几何平均的方差
            delta**3 / 3.0 - delta * dt**2 / 12.0  # 中文注释：使用梯形积分的精确方差并扣除离散网格修正项
        ) / maturity**2  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        variance = np.maximum(variance, 0.0)  # 中文注释：条件终端对数几何平均的方差
    else:  # 中文注释：处理前述条件均不成立的情况
        raise ValueError(f"Unknown target mode {target_mode!r}")  # 中文注释：输入或运行状态不合法时主动抛出异常

    values = np.empty_like(spot)  # 中文注释：计算得到的全前缀期权价格
    interior = delta > 1.0e-14  # 中文注释：标记尚未到期、应使用条件定价公式的位置
    sqrt_variance = np.sqrt(variance[interior])  # 中文注释：条件对数平均方差的平方根
    d1 = (  # 中文注释：对数正态看涨公式中的 d1
        mean_log_average[interior] - math.log(strike) + variance[interior]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    ) / sqrt_variance  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    d2 = d1 - sqrt_variance  # 中文注释：对数正态看涨公式中的 d2
    values[interior] = np.exp(-r * delta[interior]) * (  # 中文注释：开始调用该函数，并在后续各行继续传入参数
        np.exp(mean_log_average[interior] + 0.5 * variance[interior])  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        * normal_cdf(d1)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        - strike * normal_cdf(d2)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式
    maturity_points = ~interior  # 中文注释：标记已经到达到期时刻的位置
    geometric_average_at_maturity = np.exp(  # 中文注释：由完整对数积分计算到期几何平均
        observed_log_integral[maturity_points] / maturity  # 中文注释：加入截至当前时刻已经确定的对数价格积分
    )  # 中文注释：结束上一条跨多行的表达式
    values[maturity_points] = np.maximum(  # 中文注释：开始调用该函数，并在后续各行继续传入参数
        geometric_average_at_maturity - strike, 0.0  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式
    return values  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def continuous_time_zero_value() -> float:  # 中文注释：计算连续监控几何亚式期权的零时刻解析价格
    times = np.array([0.0], dtype=np.float64)  # 中文注释：从 0 到 T 的均匀时间网格
    spot = np.array([[S0]], dtype=np.float64)  # 中文注释：所有时刻的股票价格 S
    integral = np.zeros_like(spot)  # 中文注释：计算并保存变量 integral，供后续步骤使用
    return float(  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        conditional_geometric_asian_price(  # 中文注释：开始调用该函数，并在后续各行继续传入参数
            times, spot, integral, number_of_steps=30, target_mode="continuous"  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        )[0, 0]  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式


def trapezoidal_time_zero_value(number_of_steps: int) -> float:  # 中文注释：计算梯形离散支付对应的零时刻解析价格
    drift = R - 0.5 * SIGMA**2  # 中文注释：风险中性对数价格漂移 r-sigma^2/2
    mean = math.log(S0) + 0.5 * drift * T  # 中文注释：零时刻终端对数几何平均的解析均值
    variance = SIGMA**2 * T * (1.0 / 3.0 - 1.0 / (12.0 * number_of_steps**2))  # 中文注释：条件终端对数几何平均的方差
    sqrt_variance = math.sqrt(variance)  # 中文注释：条件对数平均方差的平方根
    d1 = (mean - math.log(STRIKE) + variance) / sqrt_variance  # 中文注释：对数正态看涨公式中的 d1
    d2 = d1 - sqrt_variance  # 中文注释：对数正态看涨公式中的 d2
    cdf = lambda value: 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))  # 中文注释：定义标量标准正态累积分布函数
    return math.exp(-R * T) * (  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        math.exp(mean + 0.5 * variance) * cdf(d1) - STRIKE * cdf(d2)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式


def simulate_split(  # 中文注释：模拟一个训练、验证或测试数据划分
    number_of_paths: int,  # 中文注释：声明字段或参数 number_of_paths 的数据类型
    number_of_steps: int,  # 中文注释：当前实验采用的时间步数
    rng: np.random.Generator,  # 中文注释：NumPy 随机数生成器
    target_mode: Literal["continuous", "trapezoidal"],  # 中文注释：这是上一条多行表达式中的一个参数或计算项
) -> tuple[np.ndarray, np.ndarray]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    dt = T / number_of_steps  # 中文注释：均匀时间网格的步长
    normal_increments = rng.standard_normal((number_of_paths, number_of_steps))  # 中文注释：为每条路径和每个时间步生成独立标准正态变量
    log_increments = (R - 0.5 * SIGMA**2) * dt + SIGMA * math.sqrt(dt) * normal_increments  # 中文注释：几何布朗运动对数价格的精确离散增量
    log_spot = np.empty((number_of_paths, number_of_steps + 1), dtype=np.float64)  # 中文注释：所有时刻的对数股票价格
    log_spot[:, 0] = math.log(S0)  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    log_spot[:, 1:] = math.log(S0) + np.cumsum(log_increments, axis=1)  # 中文注释：沿时间维累加增量，得到完整路径或累计积分
    spot = np.exp(log_spot)  # 中文注释：所有时刻的股票价格 S

    observed_integral = np.zeros_like(spot)  # 中文注释：已经观测到的 log(S) 梯形累计积分
    trapezoids = 0.5 * dt * (log_spot[:, :-1] + log_spot[:, 1:])  # 中文注释：计算每个相邻时间区间上的梯形积分面积
    observed_integral[:, 1:] = np.cumsum(trapezoids, axis=1)  # 中文注释：沿时间维累加增量，得到完整路径或累计积分
    times = np.linspace(0.0, T, number_of_steps + 1, dtype=np.float64)  # 中文注释：生成包含起点和终点的均匀时间网格
    average = np.empty_like(spot)  # 中文注释：截至当前时刻的几何平均价格
    average[:, 0] = S0  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    average[:, 1:] = np.exp(observed_integral[:, 1:] / times[None, 1:])  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    time_channel = np.broadcast_to(times, spot.shape)  # 中文注释：把同一时间网格广播到所有样本路径
    features = np.stack((time_channel, spot, average), axis=-1)  # 中文注释：把多个标量通道堆叠成网络输入的最后一维
    targets = conditional_geometric_asian_price(  # 中文注释：每个路径前缀对应的精确回归标签
        times,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        spot,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        observed_integral,  # 中文注释：这是上一条多行表达式中的一个参数或计算项
        number_of_steps=number_of_steps,  # 中文注释：当前实验采用的时间步数
        target_mode=target_mode,  # 中文注释：计算并保存变量 target_mode，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    return features, targets  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def make_data(  # 中文注释：依次生成训练集、验证集和测试集
    number_of_steps: int,  # 中文注释：当前实验采用的时间步数
    split_sizes: tuple[int, int, int],  # 中文注释：这是上一条多行表达式中的一个参数或计算项
    seed: int,  # 中文注释：实验随机种子
    target_mode: Literal["continuous", "trapezoidal"],  # 中文注释：这是上一条多行表达式中的一个参数或计算项
) -> dict[str, tuple[np.ndarray, np.ndarray]]:  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    rng = np.random.default_rng(seed)  # 中文注释：NumPy 随机数生成器
    train_size, validation_size, test_size = split_sizes  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    return {  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        "train": simulate_split(train_size, number_of_steps, rng, target_mode),  # 中文注释：设置结果字典中的这一项及其对应数值
        "validation": simulate_split(validation_size, number_of_steps, rng, target_mode),  # 中文注释：设置结果字典中的这一项及其对应数值
        "test": simulate_split(test_size, number_of_steps, rng, target_mode),  # 中文注释：设置结果字典中的这一项及其对应数值
    }  # 中文注释：结束上一条跨多行的表达式


def build_argument_parser() -> argparse.ArgumentParser:  # 中文注释：定义该算例支持的命令行参数
    parser = argparse.ArgumentParser(description=__doc__)  # 中文注释：命令行参数解析器
    parser.add_argument(  # 中文注释：向命令行接口增加一个可选参数
        "--methods",  # 中文注释：定义要训练哪些模型的命令行选项
        default="all",  # 中文注释：计算并保存变量 default，供后续步骤使用
        help="Comma-separated subset of PDGM,Sig-LSTM,NRDE,SON-PPDE, or 'all'.",  # 中文注释：计算并保存变量 help，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda.")  # 中文注释：向命令行接口增加一个可选参数
    parser.add_argument("--seed", type=int, default=0)  # 中文注释：向命令行接口增加一个可选参数
    parser.add_argument(  # 中文注释：向命令行接口增加一个可选参数
        "--target-mode",  # 中文注释：定义连续公式或梯形一致标签的选项
        choices=("continuous", "trapezoidal"),  # 中文注释：计算并保存变量 choices，供后续步骤使用
        default="continuous",  # 中文注释：计算并保存变量 default，供后续步骤使用
        help="Paper formula (continuous) or grid-consistent exact labels.",  # 中文注释：计算并保存变量 help，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    parser.add_argument(  # 中文注释：向命令行接口增加一个可选参数
        "--quick",  # 中文注释：定义缩小数据和 epoch 的快速自检开关
        action="store_true",  # 中文注释：计算并保存变量 action，供后续步骤使用
        help="Run a small two-epoch smoke test instead of the paper-sized protocol.",  # 中文注释：计算并保存变量 help，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    parser.add_argument("--epochs", type=int, default=None, help="Override all epoch budgets.")  # 中文注释：向命令行接口增加一个可选参数
    parser.add_argument(  # 中文注释：向命令行接口增加一个可选参数
        "--eval-branches",  # 中文注释：定义覆盖 SON--PPDE 测试分支数的选项
        type=int,  # 中文注释：计算并保存变量 type，供后续步骤使用
        default=None,  # 中文注释：计算并保存变量 default，供后续步骤使用
        help="Override SON-PPDE evaluation samples (paper: 64).",  # 中文注释：计算并保存变量 help，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    parser.add_argument(  # 中文注释：向命令行接口增加一个可选参数
        "--output-dir",  # 中文注释：定义结果 JSON 和 CSV 的输出目录选项
        type=Path,  # 中文注释：计算并保存变量 type，供后续步骤使用
        default=Path(__file__).resolve().parent / "runs" / "geometric_asian",  # 中文注释：计算并保存变量 default，供后续步骤使用
    )  # 中文注释：结束上一条跨多行的表达式
    return parser  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者


def main() -> dict[str, Any]:  # 中文注释：组装论文参数并启动完整实验
    args = build_argument_parser().parse_args()  # 中文注释：用户在命令行实际传入的参数
    if args.quick:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        number_of_steps = 8  # 中文注释：当前实验采用的时间步数
        split_sizes = (128, 64, 64)  # 中文注释：训练、验证和测试集的路径数量
        baseline_epochs = son_epochs = 2  # 中文注释：三个基线模型本次实际使用的最大 epoch 数
        patience = 2  # 中文注释：验证误差连续不改善时允许等待的轮数
        k_evaluation = 4  # 中文注释：最终 SON--PPDE 预测平均的分支数
    else:  # 中文注释：处理前述条件均不成立的情况
        number_of_steps = 30  # 中文注释：当前实验采用的时间步数
        split_sizes = (1536, 384, 512)  # 中文注释：训练、验证和测试集的路径数量
        baseline_epochs, son_epochs = 60, 80  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        patience = 10  # 中文注释：验证误差连续不改善时允许等待的轮数
        k_evaluation = 64  # 中文注释：最终 SON--PPDE 预测平均的分支数
    if args.epochs is not None:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        if args.epochs < 1:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            raise ValueError("--epochs must be positive")  # 中文注释：输入或运行状态不合法时主动抛出异常
        baseline_epochs = son_epochs = args.epochs  # 中文注释：三个基线模型本次实际使用的最大 epoch 数
    if args.eval_branches is not None:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        if args.eval_branches < 1:  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
            raise ValueError("--eval-branches must be positive")  # 中文注释：输入或运行状态不合法时主动抛出异常
        k_evaluation = args.eval_branches  # 中文注释：最终 SON--PPDE 预测平均的分支数

    config = TrainingConfig(  # 中文注释：当前实验的完整训练配置
        latent_dim=64,  # 中文注释：路径隐状态/分支系数的维数 m
        hidden_width=128,  # 中文注释：全连接隐藏层宽度 n
        batch_size=64,  # 中文注释：每个训练小批量包含的路径数
        baseline_epochs=baseline_epochs,  # 中文注释：三个基线模型本次实际使用的最大 epoch 数
        son_epochs=son_epochs,  # 中文注释：SON--PPDE 本次实际使用的最大 epoch 数
        patience=patience,  # 中文注释：验证误差连续不改善时允许等待的轮数
        branch_tau=0.2,  # 中文注释：辅助神经 SDE 的虚拟时间长度 tau
        branch_noise_dim=8,  # 中文注释：辅助 Wiener 过程的维数 q
        branch_steps=2,  # 中文注释：Euler--Maruyama 的离散步数
        k_train=1,  # 中文注释：训练时使用的随机分支样本数
        k_validation=4,  # 中文注释：验证时平均的随机分支样本数
        k_evaluation=k_evaluation,  # 中文注释：最终 SON--PPDE 预测平均的分支数
        seed=args.seed,  # 中文注释：实验随机种子
        device=args.device,  # 中文注释：运行模型的 CPU 或 GPU 设备对象
    )  # 中文注释：结束上一条跨多行的表达式
    data = make_data(number_of_steps, split_sizes, args.seed, args.target_mode)  # 中文注释：训练、验证和测试三个数据划分
    continuous_reference = continuous_time_zero_value()  # 中文注释：连续监控几何亚式期权的零时刻参考价格
    trapezoidal_reference = trapezoidal_time_zero_value(number_of_steps)  # 中文注释：梯形离散终值支付的零时刻参考价格
    initial_reference = (  # 中文注释：当前标签模式下用于计算初值误差的参考价格
        continuous_reference  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
        if args.target_mode == "continuous"  # 中文注释：判断该条件是否成立，成立时执行下面缩进代码
        else trapezoidal_reference  # 中文注释：执行本行所写的计算、函数调用或数据结构构造
    )  # 中文注释：结束上一条跨多行的表达式
    metadata = {  # 中文注释：写入结果文件的方程与实验元数据
        "pricing_ppde": "D_t u+r*S_t*D_omega u+0.5*sigma^2*S_t^2*D_omega^2 u-r*u=0",  # 中文注释：设置结果字典中的这一项及其对应数值
        "payoff": "max(exp(integral_0^T log(S_s) ds / T)-K, 0)",  # 中文注释：设置结果字典中的这一项及其对应数值
        "r": R,  # 中文注释：设置结果字典中的这一项及其对应数值
        "sigma": SIGMA,  # 中文注释：设置结果字典中的这一项及其对应数值
        "T": T,  # 中文注释：设置结果字典中的这一项及其对应数值
        "strike": STRIKE,  # 中文注释：设置结果字典中的这一项及其对应数值
        "S0": S0,  # 中文注释：设置结果字典中的这一项及其对应数值
        "number_of_steps": number_of_steps,  # 中文注释：设置结果字典中的这一项及其对应数值
        "target_mode": args.target_mode,  # 中文注释：设置结果字典中的这一项及其对应数值
        "continuous_time_zero_reference": continuous_reference,  # 中文注释：设置结果字典中的这一项及其对应数值
        "trapezoidal_time_zero_reference": trapezoidal_reference,  # 中文注释：设置结果字典中的这一项及其对应数值
        "split_sizes": {  # 中文注释：设置结果字典中的这一项及其对应数值
            "train": split_sizes[0],  # 中文注释：设置结果字典中的这一项及其对应数值
            "validation": split_sizes[1],  # 中文注释：设置结果字典中的这一项及其对应数值
            "test": split_sizes[2],  # 中文注释：设置结果字典中的这一项及其对应数值
        },  # 中文注释：结束上一条跨多行的表达式
        "quick_mode": args.quick,  # 中文注释：设置结果字典中的这一项及其对应数值
    }  # 中文注释：结束上一条跨多行的表达式
    return run_benchmark(  # 中文注释：结束当前函数并把本行表达式的结果返回给调用者
        experiment_name="Geometric-Asian Black-Scholes benchmark",  # 中文注释：计算并保存变量 experiment_name，供后续步骤使用
        raw_data=data,  # 中文注释：计算并保存变量 raw_data，供后续步骤使用
        config=config,  # 中文注释：当前实验的完整训练配置
        methods=parse_methods(args.methods),  # 中文注释：计算并保存变量 methods，供后续步骤使用
        output_directory=args.output_dir,  # 中文注释：计算并保存变量 output_directory，供后续步骤使用
        initial_reference=initial_reference,  # 中文注释：当前标签模式下用于计算初值误差的参考价格
        metadata=metadata,  # 中文注释：写入结果文件的方程与实验元数据
    )  # 中文注释：结束上一条跨多行的表达式


if __name__ == "__main__":  # 中文注释：仅在直接运行本文件时进入脚本主程序
    main()  # 中文注释：调用主函数，开始生成数据、训练并评估模型
