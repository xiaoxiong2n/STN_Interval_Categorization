"""JIT 加速版 sample frequency 训练：所有 session 共享一套 8x9+2 参数。

参数布局保持原始 `learning_sample_freq_72_all.py` 的逻辑：
- 前 72 个参数：8 个 interval x 9 类 pseudo neuron 的 sample frequency；
- 每个 interval 内 9 个 sample frequency 归一化后和为 1；
- 第 73 个参数：inhibition/slow 条件使用的 scale；
- 第 74 个参数：activation/fast 条件使用的 scale_fast。

训练 loss 使用 JIT 加速的 choice-only 模拟，不生成完整 firing-rate trace。
prediction 阶段仍由 `prediction_pseudo_population_pace_rate_72.py` 负责生成完整输出。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from learning_sample_freq_72_common import (
    GAConfig,
    InputPaths,
    config_from_args,
    load_warm_start,
    parse_float_vector,
    paths_from_args,
    run_global_fit,
    save_pickle,
    targets_from_args,
)


def run_optimization(
    paths: InputPaths,
    target_curves,
    config: GAConfig,
    warm_start_path=None,
) -> dict:
    """运行一次全局 GA；所有 session 共享同一个 74 参数个体。"""
    warm_start = load_warm_start(warm_start_path)
    return run_global_fit(paths=paths, target_curves=target_curves, config=config, warm_start=warm_start)


def main() -> None:
    """脚本入口。"""
    args = build_parser().parse_args()
    paths = paths_from_args(args)
    config = config_from_args(args)
    target_curves = targets_from_args(args)

    result = run_optimization(
        paths=paths,
        target_curves=target_curves,
        config=config,
        warm_start_path=args.warm_start_path,
    )
    save_pickle(result, args.output_path)
    print(f"结果已保存: {args.output_path}")


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数；所有 default 直接写在这里，便于查看和修改。"""
    parser = argparse.ArgumentParser(description="全 session 共享一套 8x9 sample frequency 参数的 JIT 训练脚本")
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=Path("./PhotometryDataForModelling/STN_PhotometryAll_PSTH_Sum.mat"),
        help="MATLAB PSTH 数据路径",
    )
    parser.add_argument(
        "--pseudo-params-path",
        type=Path,
        default=Path("./data/pseudo_population_params.pkl"),
        help="pseudo population 参数 pickle 路径",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/sample_freq.pkl"),
        help="结果 pickle 输出路径",
    )
    parser.add_argument("--population-size", type=int, default=1000, help="GA 种群大小")
    parser.add_argument("--generations", type=int, default=1000, help="GA 迭代代数")
    parser.add_argument("--processes", type=int, default=200, help="并行进程数；0 表示使用全部 CPU，1 表示单进程")
    parser.add_argument("--seed", type=int, default=1234, help="Python/numpy 随机种子")
    parser.add_argument("--sample-multiplier", type=int, default=100, help="采样频率转训练模拟次数的倍数")
    parser.add_argument("--sample-init-min", type=float, default=0.01, help="初始采样频率随机下界")
    parser.add_argument("--scale-min", type=float, default=0.8, help="scale 下界")
    parser.add_argument("--scale-max", type=float, default=1.0, help="scale 上界")
    parser.add_argument("--scale-fast-min", type=float, default=1.0, help="scale_fast 下界")
    parser.add_argument("--scale-fast-max", type=float, default=1.5, help="scale_fast 上界")
    parser.add_argument("--crossover-prob", type=float, default=0.7, help="交叉概率")
    parser.add_argument("--mutation-prob", type=float, default=0.3, help="个体变异概率")
    parser.add_argument("--mutation-indpb", type=float, default=0.3, help="单个参数变异概率")
    parser.add_argument("--mutation-scale", type=float, default=0.1, help="高斯变异标准差相对参数范围的比例")
    parser.add_argument("--crossover-alpha", type=float, default=0.5, help="线性混合交叉系数")
    parser.add_argument("--tournament-size", type=int, default=3, help="锦标赛选择大小")
    parser.add_argument("--hof-size", type=int, default=5, help="HallOfFame 保存个体数")
    parser.add_argument("--print-every", type=int, default=1, help="每隔多少代打印一次 best；0 表示只打印首尾")
    parser.add_argument("--warm-start-path", type=Path, default=None, help="可选 warm start pickle 路径")
    parser.add_argument(
        "--target-control",
        type=lambda value: parse_float_vector(value, 8, "target-control"),
        default=(0.0626, 0.1266, 0.2474, 0.3625, 0.6296, 0.7315, 0.8312, 0.8813),
        help="control 目标曲线，8 个逗号分隔数值",
    )
    parser.add_argument(
        "--target-inhibition",
        type=lambda value: parse_float_vector(value, 8, "target-inhibition"),
        default=(0.0143, 0.0458, 0.1092, 0.1783, 0.3904, 0.5019, 0.6390, 0.7249),
        help="inhibition 目标曲线，8 个逗号分隔数值",
    )
    parser.add_argument(
        "--target-activation",
        type=lambda value: parse_float_vector(value, 8, "target-activation"),
        default=(0.1200, 0.2342, 0.4261, 0.5552, 0.7703, 0.8378, 0.9030, 0.9404),
        help="activation 目标曲线，8 个逗号分隔数值",
    )
    return parser


if __name__ == "__main__":
    main()
