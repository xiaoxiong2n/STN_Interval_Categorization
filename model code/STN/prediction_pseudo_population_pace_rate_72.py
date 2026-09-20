"""pseudo population pace-rate 预测和画图脚本。

这个脚本对应非 `_9` 的 sample frequency 参数布局，保留原始预测数据结构：

    [prediction_data, prediction_data_fast, prediction_data_slow]

其中每个 prediction_data 是 session 列表，每个 session 内包含 16 个 condition：
8 个 interval x 2 个 outcome。每条样本记录仍是：

    [完整 FR trace..., choice, interval, outcome]

支持两种 sample frequency 参数来源：
- `--sample-mode global`：读取 `best_individual`，所有 session 共享一套 8x9+2 参数；
- `--sample-mode per-session`：读取 `session_results`，每个 session 使用自己的 8x9+2 参数。
`sample-mode` 同时决定画图范围：global 画 aggregate，per-session 逐 session 画图。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

from Utils import fit_4para_logis_fun, simulate_single_trial


# =========================
# 参数布局和条件常量
# =========================

CONDITION_OFF = 0
CONDITION_FAST = 1
CONDITION_SLOW = 2
INTERVAL_GROUP_COUNT = 8
NEURON_TYPE_COUNT = 9
SAMPLE_PARAM_COUNT = INTERVAL_GROUP_COUNT * NEURON_TYPE_COUNT
SCALE_INDEX = SAMPLE_PARAM_COUNT
SCALE_FAST_INDEX = SAMPLE_PARAM_COUNT + 1
PARAM_COUNT = SAMPLE_PARAM_COUNT + 2


@dataclass(frozen=True)
class RuntimeConfig:
    """一次 prediction/plot 运行所需的全部配置。"""

    mat_path: Path
    pseudo_params_path: Path
    sample_freq_path: Path
    prediction_output_path: Path
    figure_dir: Path
    figure_prefix: str
    sample_mode: str
    sample_multiplier: int
    selected_sessions: list[int] | None
    seed: int | None
    run_prediction: bool
    run_plot: bool
    show_plots: bool


def parse_session_selection(text: str | None) -> list[int] | None:
    """解析 session 子集参数，支持 '0,2,5' 或 '0-3,7'。"""
    if text is None or text.strip() == "":
        return None

    sessions: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            sessions.extend(range(int(start_text), int(end_text) + 1))
        else:
            sessions.append(int(token))
    return sessions


# =========================
# 数据和参数读取
# =========================


def read_data_from_mat(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取 time 和 CueInterval_type，避免依赖 Utils.read_data 中的固定路径。"""
    mat_data = loadmat(mat_path)
    times = np.asarray(mat_data["time"].reshape(-1), dtype=float)
    cue_intervals = np.asarray(mat_data["CueInterval_type"].reshape(-1), dtype=float)
    validate_interval_count(cue_intervals)
    return times, cue_intervals


def validate_interval_count(cue_intervals: np.ndarray) -> None:
    """确认数据中的 interval 数量和 8x9 参数布局一致。"""
    if len(cue_intervals) != INTERVAL_GROUP_COUNT:
        raise ValueError(
            f"当前脚本要求 {INTERVAL_GROUP_COUNT} 个 interval，对应 8x9 参数布局；"
            f"实际读取到 {len(cue_intervals)} 个 interval"
        )


def load_pseudo_population_params(pseudo_params_path: Path):
    """读取 pseudo population 拟合结果。"""
    return pd.read_pickle(pseudo_params_path)


def load_sample_parameters(sample_freq_path: Path, sample_mode: str) -> dict[int | str, list[float]]:
    """读取 sample frequency 参数。

    返回值：
    - global 模式：{"global": [74 个参数]}
    - per-session 模式：{session_idx: [74 个参数], ...}
    """
    result = pd.read_pickle(sample_freq_path)
    if sample_mode == "global":
        if not isinstance(result, dict) or "best_individual" not in result:
            raise ValueError(f"global 模式要求 sample freq 文件包含 best_individual: {sample_freq_path}")
        params = list(result["best_individual"])
        validate_parameter_vector(params, label="global best_individual")
        return {"global": params}

    if not isinstance(result, dict) or "session_results" not in result:
        raise ValueError(
            "per-session 模式要求 sample freq 文件包含 session_results；"
            "请使用 learning_sample_freq_72_per_session.py 的输出"
        )

    session_params: dict[int | str, list[float]] = {}
    for item in result["session_results"]:
        session_idx = int(item["session_idx"])
        params = list(item["best_individual"])
        validate_parameter_vector(params, label=f"session {session_idx} best_individual")
        session_params[session_idx] = params
    return session_params


def validate_parameter_vector(params: list[float], label: str) -> None:
    """检查单套 sample frequency 参数长度是否为 8x9+2。"""
    if len(params) != PARAM_COUNT:
        raise ValueError(f"{label} 应包含 {PARAM_COUNT} 个参数，当前是 {len(params)} 个")


def resolve_sessions(total_sessions: int, selected_sessions: list[int] | None) -> list[int]:
    """确定本次 prediction/plot 使用哪些 session。"""
    if selected_sessions is None:
        return list(range(total_sessions))

    invalid = [idx for idx in selected_sessions if idx < 0 or idx >= total_sessions]
    if invalid:
        raise ValueError(f"session 索引超出范围: {invalid}; total_sessions={total_sessions}")
    return selected_sessions


def params_for_session(sample_params: dict[int | str, list[float]], sample_mode: str, session_idx: int) -> list[float]:
    """根据当前模式取一个 session 应使用的 74 个参数。"""
    if sample_mode == "global":
        return list(sample_params["global"])
    if session_idx not in sample_params:
        raise ValueError(f"per-session 参数文件中缺少 session {session_idx} 的 best_individual")
    return list(sample_params[session_idx])


# =========================
# Prediction
# =========================


def run_prediction(config: RuntimeConfig):
    """运行 prediction，并按原始结构返回 [off, fast, slow]。"""
    if config.seed is not None:
        np.random.seed(config.seed)

    times, cue_intervals = read_data_from_mat(config.mat_path)
    fitting_results = load_pseudo_population_params(config.pseudo_params_path)
    sample_params = load_sample_parameters(config.sample_freq_path, config.sample_mode)
    session_indices = resolve_sessions(len(fitting_results), config.selected_sessions)
    conditions = build_conditions(cue_intervals)

    prediction_off = []
    prediction_fast = []
    prediction_slow = []

    for session_idx in session_indices:
        print(f"predict session {session_idx}")
        params = params_for_session(sample_params, config.sample_mode, session_idx)
        session_off, session_fast, session_slow = predict_one_session(
            times=times,
            cue_intervals=cue_intervals,
            conditions=conditions,
            fitting_result=fitting_results[session_idx],
            sample_params=params,
            sample_multiplier=config.sample_multiplier,
            session_idx=session_idx,
        )
        prediction_off.append(session_off)
        prediction_fast.append(session_fast)
        prediction_slow.append(session_slow)

    return [prediction_off, prediction_fast, prediction_slow]


def build_conditions(cue_intervals: np.ndarray) -> list[tuple[float, bool]]:
    """生成原始脚本使用的 16 个 condition：先 outcome=True，再 outcome=False。"""
    return [(float(interval), bool(outcome)) for outcome in [1, 0] for interval in cue_intervals]


def predict_one_session(
    times: np.ndarray,
    cue_intervals: np.ndarray,
    conditions: list[tuple[float, bool]],
    fitting_result,
    sample_params: list[float],
    sample_multiplier: int,
    session_idx: int,
):
    """对一个 session 运行 off/fast/slow 三种条件预测。"""
    condition_index = {condition: idx for idx, condition in enumerate(conditions)}
    session_off = [[] for _ in conditions]
    session_fast = [[] for _ in conditions]
    session_slow = [[] for _ in conditions]

    sample_freq = np.asarray(sample_params[:SAMPLE_PARAM_COUNT], dtype=float).reshape(
        INTERVAL_GROUP_COUNT,
        NEURON_TYPE_COUNT,
    )
    scale_slow = float(sample_params[SCALE_INDEX])
    scale_fast = float(sample_params[SCALE_FAST_INDEX])

    for neuron_idx, neuron_result in enumerate(fitting_result):
        if neuron_idx >= NEURON_TYPE_COUNT:
            continue
        print(f"  session {session_idx}, neuron {neuron_idx}")
        neuron_params = list(neuron_result["best_individuals"][0])
        f_tick, fr_baseline, a_cue, fr_action_peak, lambda_action, sigma_noise, t_threshold = neuron_params

        for interval_idx, interval in enumerate(cue_intervals):
            num_sample = int(sample_freq[interval_idx][neuron_idx] * sample_multiplier)
            if num_sample <= 0:
                continue

            for _ in range(num_sample):
                append_trial(
                    bucket=session_off,
                    condition_index=condition_index,
                    times=times,
                    interval=float(interval),
                    f_tick=f_tick,
                    fr_baseline=fr_baseline,
                    a_cue=a_cue,
                    fr_action_peak=fr_action_peak,
                    lambda_action=lambda_action,
                    sigma_noise=sigma_noise,
                    t_threshold=t_threshold,
                )
                append_trial(
                    bucket=session_fast,
                    condition_index=condition_index,
                    times=times,
                    interval=float(interval),
                    f_tick=f_tick * scale_fast,
                    fr_baseline=fr_baseline,
                    a_cue=a_cue * scale_fast,
                    fr_action_peak=fr_action_peak,
                    lambda_action=lambda_action,
                    sigma_noise=sigma_noise,
                    t_threshold=t_threshold,
                )
                append_trial(
                    bucket=session_slow,
                    condition_index=condition_index,
                    times=times,
                    interval=float(interval),
                    f_tick=f_tick * scale_slow,
                    fr_baseline=fr_baseline,
                    a_cue=a_cue * scale_slow,
                    fr_action_peak=fr_action_peak,
                    lambda_action=lambda_action,
                    sigma_noise=sigma_noise,
                    t_threshold=t_threshold,
                )

    return session_off, session_fast, session_slow


def append_trial(
    bucket: list[list[np.ndarray]],
    condition_index: dict[tuple[float, bool], int],
    times: np.ndarray,
    interval: float,
    f_tick: float,
    fr_baseline: float,
    a_cue: float,
    fr_action_peak: float,
    lambda_action: float,
    sigma_noise: float,
    t_threshold: float,
) -> None:
    """模拟一个 trial，并追加到对应 condition。"""
    firing_rate, choice, outcome = simulate_single_trial(
        times=times,
        interval=interval,
        f_tick=f_tick,
        FR_baseline=fr_baseline,
        A_cue=a_cue,
        FR_action_peak=fr_action_peak,
        lambda_action=lambda_action,
        sigma_noise=sigma_noise,
        T_threshold=t_threshold,
    )
    trial_data = np.asarray(list(firing_rate) + [choice, interval, outcome], dtype=float)
    bucket[condition_index[(interval, bool(outcome))]].append(trial_data)


def save_prediction(prediction_data, output_path: Path) -> None:
    """保存 prediction pickle。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(prediction_data, output_path)


# =========================
# Plot
# =========================


def plot_prediction(prediction_data, config: RuntimeConfig) -> list[Path]:
    """按 sample-mode 画图，并返回保存路径。"""
    times, cue_intervals = read_data_from_mat(config.mat_path)
    saved_paths: list[Path] = []

    if config.sample_mode == "global":
        figure_dir = scoped_figure_dir(config, "aggregate")
        saved_paths.extend(
            plot_one_scope(
                prediction_data=prediction_data,
                times=times,
                cue_intervals=cue_intervals,
                figure_dir=figure_dir,
                figure_prefix=config.figure_prefix,
                title_suffix="aggregate",
                show_plots=config.show_plots,
            )
        )

    if config.sample_mode == "per-session":
        session_labels = list(range(len(prediction_data[CONDITION_OFF]))) if config.selected_sessions is None else config.selected_sessions
        for session_pos in range(len(prediction_data[CONDITION_OFF])):
            session_label = session_labels[session_pos] if session_pos < len(session_labels) else session_pos
            session_prediction = [
                [prediction_data[CONDITION_OFF][session_pos]],
                [prediction_data[CONDITION_FAST][session_pos]],
                [prediction_data[CONDITION_SLOW][session_pos]],
            ]
            figure_dir = scoped_figure_dir(config, "per_session")
            saved_paths.extend(
                plot_one_scope(
                    prediction_data=session_prediction,
                    times=times,
                    cue_intervals=cue_intervals,
                    figure_dir=figure_dir,
                    figure_prefix=f"{config.figure_prefix}_session_{session_label:02d}",
                    title_suffix=f"session {session_label}",
                    show_plots=config.show_plots,
                )
            )

    return saved_paths


def scoped_figure_dir(config: RuntimeConfig, plot_scope: str) -> Path:
    """按脚本类型和绘图范围拆分输出目录，避免不同 condition 的图混在一起。"""
    figure_dir = config.figure_dir / f"pace_rate_72_{plot_scope}"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir


def plot_one_scope(
    prediction_data,
    times: np.ndarray,
    cue_intervals: np.ndarray,
    figure_dir: Path,
    figure_prefix: str,
    title_suffix: str,
    show_plots: bool,
) -> list[Path]:
    """对一个数据范围画 psychometric 和 firing-rate 两张图。"""
    conditions = build_conditions(cue_intervals)
    choice_long = compute_choice_curve(prediction_data[CONDITION_OFF], cue_intervals, conditions)
    choice_long_fast = compute_choice_curve(prediction_data[CONDITION_FAST], cue_intervals, conditions)
    choice_long_slow = compute_choice_curve(prediction_data[CONDITION_SLOW], cue_intervals, conditions)

    psychometric_path = figure_dir / f"{figure_prefix}_psychophysical_curve.png"
    firing_rate_path = figure_dir / f"{figure_prefix}_neuron_firing_rate.png"

    plot_psychometric_curve(
        cue_intervals=cue_intervals,
        choice_long=choice_long,
        choice_long_fast=choice_long_fast,
        choice_long_slow=choice_long_slow,
        output_path=psychometric_path,
        title_suffix=title_suffix,
        show_plots=show_plots,
    )

    plot_firing_rate(
        prediction_off=prediction_data[CONDITION_OFF],
        times=times,
        cue_intervals=cue_intervals,
        output_path=firing_rate_path,
        title_suffix=title_suffix,
        show_plots=show_plots,
    )

    return [psychometric_path, firing_rate_path]


def compute_choice_curve(session_data_list, cue_intervals: np.ndarray, conditions: list[tuple[float, bool]]) -> np.ndarray:
    """从 prediction 数据中统计每个 interval 的 P(long)。"""
    choice_counts = np.zeros((len(cue_intervals), 2), dtype=float)
    interval_to_idx = {float(interval): idx for idx, interval in enumerate(cue_intervals)}

    for condition_idx, condition in enumerate(conditions):
        interval_idx = interval_to_idx[condition[0]]
        for session_data in session_data_list:
            condition_data = session_data[condition_idx]
            if len(condition_data) == 0:
                continue
            choice = int(condition_data[0][-3])
            choice_counts[interval_idx, choice] += len(condition_data)

    curve = np.full(len(cue_intervals), np.nan, dtype=float)
    for interval_idx in range(len(cue_intervals)):
        total = choice_counts[interval_idx].sum()
        if total > 0:
            curve[interval_idx] = choice_counts[interval_idx, 1] / total
    return curve


def plot_psychometric_curve(
    cue_intervals: np.ndarray,
    choice_long: np.ndarray,
    choice_long_fast: np.ndarray,
    choice_long_slow: np.ndarray,
    output_path: Path,
    title_suffix: str,
    show_plots: bool,
) -> None:
    """画 psychometric curve。"""
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    plot_curve_with_fit(ax, cue_intervals, choice_long, color="black", label="control")
    plot_curve_with_fit(ax, cue_intervals, choice_long_fast, color="blue", label="fast")
    plot_curve_with_fit(ax, cue_intervals, choice_long_slow, color="red", label="slow")
    ax.axvline(x=1.5, ymin=0, ymax=1, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Cue interval")
    ax.set_ylabel("Predict(long)")
    ax.set_title(f"Psychometric {title_suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    finish_figure(fig, show_plots)


def plot_curve_with_fit(ax, cue_intervals: np.ndarray, choice_long: np.ndarray, color: str, label: str) -> None:
    """画散点和四参数 logistic 拟合；数据不足时只画散点。"""
    valid = np.isfinite(choice_long)
    ax.scatter(cue_intervals[valid], choice_long[valid], color=color, label=label)
    if valid.sum() < 4:
        return
    try:
        stim_range, fit_curve, params, cov = fit_4para_logis_fun(cue_intervals[valid], choice_long[valid])
        ax.plot(stim_range, fit_curve, color=color)
    except Exception as exc:
        print(f"{label} logistic 拟合失败，仅保留散点: {exc}")


def plot_firing_rate(
    prediction_off,
    times: np.ndarray,
    cue_intervals: np.ndarray,
    output_path: Path,
    title_suffix: str,
    show_plots: bool,
) -> None:
    """画每个 interval 下 outcome=True/False 的 firing-rate trace。"""
    plot_data = collect_mean_trace_by_condition(prediction_off, len(cue_intervals), len(times))
    fig = plt.figure(figsize=(8, 4), dpi=300)
    line_width = 2
    transparency = 0.3

    for interval_idx, interval in enumerate(cue_intervals):
        correct_traces = plot_data[interval_idx]
        wrong_traces = plot_data[interval_idx + len(cue_intervals)]
        ax = plt.subplot(2, 4, interval_idx + 1)

        plot_trace_group(ax, times, correct_traces, color="blue", label="outcome=True", line_width=line_width, alpha=transparency)
        plot_trace_group(ax, times, wrong_traces, color="red", label="outcome=False", line_width=line_width, alpha=transparency)
        ax.axvline(x=0, color="gray", linestyle="--", linewidth=1)
        ax.axvline(x=1.5, color="gray", linestyle="--", linewidth=1)
        ax.axvline(x=interval, color="green", linestyle="--", linewidth=1)
        ax.set_xlabel("Time(s)")
        ax.set_ylabel("Activity")
        ax.set_title(f"{interval:.2f}s")
        ax.legend(fontsize=6)

    fig.suptitle(f"Firing rate {title_suffix}")
    fig.tight_layout()
    fig.savefig(output_path)
    finish_figure(fig, show_plots)


def collect_mean_trace_by_condition(session_data_list, n_intervals: int, n_timepoints: int) -> list[np.ndarray]:
    """对每个 condition，先在 session 内平均 trial，再保留 session 间样本用于画均值和 SE。"""
    traces_by_condition: list[list[np.ndarray]] = [[] for _ in range(n_intervals * 2)]
    for condition_idx in range(n_intervals * 2):
        for session_data in session_data_list:
            condition_data = session_data[condition_idx]
            if len(condition_data) == 0:
                continue
            trial_matrix = np.asarray(condition_data)
            traces_by_condition[condition_idx].append(np.mean(trial_matrix[:, :n_timepoints], axis=0))

    return [
        np.asarray(traces, dtype=float) if traces else np.empty((0, n_timepoints), dtype=float)
        for traces in traces_by_condition
    ]


def plot_trace_group(ax, times: np.ndarray, traces: np.ndarray, color: str, label: str, line_width: float, alpha: float) -> None:
    """画一组 session-level trace 的均值和标准误。"""
    if traces.shape[0] == 0:
        return
    mean_trace = np.mean(traces, axis=0)
    se_trace = np.std(traces, axis=0) / np.sqrt(traces.shape[0])
    ax.plot(times, mean_trace, color=color, linewidth=line_width, label=label)
    ax.fill_between(times, mean_trace - se_trace, mean_trace + se_trace, color=color, alpha=alpha, edgecolor="none")


def finish_figure(fig, show_plots: bool) -> None:
    """根据配置显示或关闭图。"""
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


# =========================
# Main
# =========================


def main() -> None:
    """脚本入口：按配置运行 prediction 和 plot。"""
    config = config_from_args(build_parser().parse_args())

    if config.run_prediction:
        prediction_data = run_prediction(config)
        save_prediction(prediction_data, config.prediction_output_path)
        print(f"prediction 已保存: {config.prediction_output_path}")
    else:
        prediction_data = pd.read_pickle(config.prediction_output_path)

    if config.run_plot:
        saved_paths = plot_prediction(prediction_data, config)
        for path in saved_paths:
            print(f"figure 已保存: {path}")


def config_from_args(args: argparse.Namespace) -> RuntimeConfig:
    """从 argparse 结果构造 RuntimeConfig。"""
    sample_freq_path = resolve_mode_path(args.sample_freq_path, args.sample_mode)
    prediction_output_path = resolve_mode_path(args.prediction_output_path, args.sample_mode)
    return RuntimeConfig(
        mat_path=args.mat_path,
        pseudo_params_path=args.pseudo_params_path,
        sample_freq_path=sample_freq_path,
        prediction_output_path=prediction_output_path,
        figure_dir=args.figure_dir,
        figure_prefix=args.figure_prefix,
        sample_mode=args.sample_mode,
        sample_multiplier=args.sample_multiplier,
        selected_sessions=parse_session_selection(args.sessions),
        seed=args.seed,
        run_prediction=not args.skip_prediction,
        run_plot=not args.skip_plot,
        show_plots=args.show_plots,
    )


def resolve_mode_path(path: Path, sample_mode: str) -> Path:
    """global 模式原样使用路径；per-session 模式自动追加 _per_session。"""
    if sample_mode == "global":
        return path
    if path.stem.endswith("_per_session"):
        return path
    return path.with_name(f"{path.stem}_per_session{path.suffix}")


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数；所有 default 直接写在这里，便于查看和修改。"""
    parser = argparse.ArgumentParser(description="运行 8x9 pseudo-neuron pace-rate prediction 并保存图。")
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
        help="pseudo population 参数 pickle",
    )
    parser.add_argument(
        "--sample-freq-path",
        type=Path,
        default=Path("./data/sample_freq.pkl"),
        help="sample frequency 参数 pickle",
    )
    parser.add_argument(
        "--prediction-output-path",
        type=Path,
        default=Path("./data/pseudo_population_prediction_pace_rate.pkl"),
        help="prediction pickle 输出路径",
    )
    parser.add_argument("--figure-dir", type=Path, default=Path("./figs"), help="图像输出目录")
    parser.add_argument("--figure-prefix", type=str, default="prediction_pace_rate", help="输出图文件名前缀")
    parser.add_argument(
        "--sample-mode",
        choices=("global", "per-session"),
        default="global",
        help="global 使用传入路径并画 aggregate；per-session 自动给路径加 _per_session 并逐 session 画图",
    )
    parser.add_argument("--sample-multiplier", type=int, default=1000, help="sample frequency 转 prediction 模拟次数的倍数")
    parser.add_argument("--sessions", type=str, default=None, help="可选 session 子集，例如 '0,2,5' 或 '0-3'；默认全部")
    parser.add_argument("--seed", type=int, default=None, help="可选 numpy 随机种子；不传则保持原始非固定行为")
    parser.add_argument("--skip-prediction", action="store_true", help="跳过 prediction，只读取 prediction-output-path 画图")
    parser.add_argument("--skip-plot", action="store_true", help="只运行 prediction，不画图")
    parser.add_argument("--show-plots", action="store_true", help="保存后显示图；默认只保存并关闭")
    return parser


if __name__ == "__main__":
    main()
