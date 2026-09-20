"""8 个 interval 分组版 sample frequency 训练的 JIT 公共实现。

这个模块服务于非 `_9` 的 sample frequency 脚本。参数布局保持原始
`learning_sample_freq_72_all.py` 的科学含义：

- 前 72 个参数是 8 个 interval x 9 类 pseudo neuron 的 sample frequency；
- 每个 interval 内 9 个 sample frequency 会归一化到和为 1；
- 第 73 个参数是 inhibition/slow 条件使用的 scale；
- 第 74 个参数是 activation/fast 条件使用的 scale_fast。

JIT 加速只用于训练阶段的 choice/loss 计算。prediction 阶段仍调用
`Utils.simulate_single_trial` 生成完整 firing-rate trace，以保留输出结构。
"""

from __future__ import annotations

import multiprocessing
import random
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from deap import base, creator, tools
from numba import njit

from learning_sample_freq_9_common import (
    GAConfig,
    InputPaths,
    ObjectiveConfig,
    config_from_args,
    get_session_count,
    load_data_cache,
    parse_float_vector,
    parse_session_indices,
    paths_from_args,
    save_pickle,
    targets_from_args,
    _simulate_choice_jit,
)


# =========================
# 参数布局常量
# =========================

INTERVAL_GROUP_COUNT = 8
NEURON_TYPE_COUNT = 9
SAMPLE_PARAM_COUNT = INTERVAL_GROUP_COUNT * NEURON_TYPE_COUNT
SCALE_INDEX = SAMPLE_PARAM_COUNT
SCALE_FAST_INDEX = SAMPLE_PARAM_COUNT + 1
PARAM_COUNT = SAMPLE_PARAM_COUNT + 2


# =========================
# JIT loss
# =========================


@njit(cache=True)
def _choice_loss_from_sums(choices_off_sum, choices_slow_sum, choices_fast_sum, choice_counts, targets):
    """把每个 interval 的 choice 累加值转成三条目标曲线的平方误差。"""
    loss = 0.0
    for interval_idx in range(len(choice_counts)):
        if choice_counts[interval_idx] == 0.0:
            return np.nan
        choice_off = choices_off_sum[interval_idx] / choice_counts[interval_idx]
        choice_slow = choices_slow_sum[interval_idx] / choice_counts[interval_idx]
        choice_fast = choices_fast_sum[interval_idx] / choice_counts[interval_idx]
        loss += (choice_off - targets[0, interval_idx]) ** 2
        loss += (choice_slow - targets[1, interval_idx]) ** 2
        loss += (choice_fast - targets[2, interval_idx]) ** 2
    return loss


@njit(cache=True)
def _global_interval_loss_core(params, targets, times, cue_intervals, neuron_params, neuron_indices, sample_multiplier):
    """全 session 共享 74 参数的 loss；每个 interval 使用自己的 9 个 sample frequency。"""
    n_intervals = len(cue_intervals)
    choices_off_sum = np.zeros(n_intervals)
    choices_slow_sum = np.zeros(n_intervals)
    choices_fast_sum = np.zeros(n_intervals)
    choice_counts = np.zeros(n_intervals)

    scale_slow = params[SCALE_INDEX]
    scale_fast = params[SCALE_FAST_INDEX]

    for row_idx in range(neuron_params.shape[0]):
        neuron_idx = neuron_indices[row_idx]
        if neuron_idx < 0 or neuron_idx >= NEURON_TYPE_COUNT:
            continue

        f_tick = neuron_params[row_idx, 0]
        fr_baseline = neuron_params[row_idx, 1]
        a_cue = neuron_params[row_idx, 2]
        fr_action_peak = neuron_params[row_idx, 3]
        lambda_action = neuron_params[row_idx, 4]
        sigma_noise = neuron_params[row_idx, 5]
        t_threshold = neuron_params[row_idx, 6]

        for interval_idx in range(n_intervals):
            interval = cue_intervals[interval_idx]
            sample_idx = interval_idx * NEURON_TYPE_COUNT + neuron_idx
            num_sample = int(params[sample_idx] * sample_multiplier)

            for _ in range(num_sample):
                choices_off_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick,
                    a_cue,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_slow_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale_slow,
                    a_cue * scale_slow,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_fast_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale_fast,
                    a_cue * scale_fast,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choice_counts[interval_idx] += 1.0

    return _choice_loss_from_sums(choices_off_sum, choices_slow_sum, choices_fast_sum, choice_counts, targets)


@njit(cache=True)
def _session_interval_loss_core(
    params,
    targets,
    times,
    cue_intervals,
    neuron_params,
    session_indices,
    neuron_indices,
    target_session_idx,
    sample_multiplier,
):
    """单 session 74 参数 loss；只使用目标 session 的 pseudo neuron。"""
    n_intervals = len(cue_intervals)
    choices_off_sum = np.zeros(n_intervals)
    choices_slow_sum = np.zeros(n_intervals)
    choices_fast_sum = np.zeros(n_intervals)
    choice_counts = np.zeros(n_intervals)

    scale_slow = params[SCALE_INDEX]
    scale_fast = params[SCALE_FAST_INDEX]

    for row_idx in range(neuron_params.shape[0]):
        if session_indices[row_idx] != target_session_idx:
            continue

        neuron_idx = neuron_indices[row_idx]
        if neuron_idx < 0 or neuron_idx >= NEURON_TYPE_COUNT:
            continue

        f_tick = neuron_params[row_idx, 0]
        fr_baseline = neuron_params[row_idx, 1]
        a_cue = neuron_params[row_idx, 2]
        fr_action_peak = neuron_params[row_idx, 3]
        lambda_action = neuron_params[row_idx, 4]
        sigma_noise = neuron_params[row_idx, 5]
        t_threshold = neuron_params[row_idx, 6]

        for interval_idx in range(n_intervals):
            interval = cue_intervals[interval_idx]
            sample_idx = interval_idx * NEURON_TYPE_COUNT + neuron_idx
            num_sample = int(params[sample_idx] * sample_multiplier)

            for _ in range(num_sample):
                choices_off_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick,
                    a_cue,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_slow_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale_slow,
                    a_cue * scale_slow,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_fast_sum[interval_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale_fast,
                    a_cue * scale_fast,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choice_counts[interval_idx] += 1.0

    return _choice_loss_from_sums(choices_off_sum, choices_slow_sum, choices_fast_sum, choice_counts, targets)


def global_interval_prediction_loss(params: Iterable[float], objective: ObjectiveConfig) -> float:
    """计算全 session 共享 74 参数的 JIT loss。"""
    cache = load_data_cache(objective.paths)
    validate_interval_count(cache.cue_intervals)
    return float(
        _global_interval_loss_core(
            np.asarray(params, dtype=np.float64),
            objective.target_curves,
            cache.times,
            cache.cue_intervals,
            cache.neuron_params,
            cache.neuron_indices,
            objective.sample_multiplier,
        )
    )


def session_interval_prediction_loss(params: Iterable[float], objective: ObjectiveConfig) -> float:
    """计算单个 session 的 74 参数 JIT loss。"""
    if objective.session_idx is None:
        raise ValueError("session_interval_prediction_loss 需要设置 session_idx")

    cache = load_data_cache(objective.paths)
    validate_interval_count(cache.cue_intervals)
    if objective.session_idx < 0 or objective.session_idx >= cache.n_sessions:
        raise ValueError(f"session_idx 超出范围: {objective.session_idx}; n_sessions={cache.n_sessions}")

    return float(
        _session_interval_loss_core(
            np.asarray(params, dtype=np.float64),
            objective.target_curves,
            cache.times,
            cache.cue_intervals,
            cache.neuron_params,
            cache.session_indices,
            cache.neuron_indices,
            objective.session_idx,
            objective.sample_multiplier,
        )
    )


def validate_interval_count(cue_intervals: np.ndarray) -> None:
    """确认数据中的 interval 数量和 8x9 参数布局一致。"""
    if len(cue_intervals) != INTERVAL_GROUP_COUNT:
        raise ValueError(
            f"当前脚本要求 {INTERVAL_GROUP_COUNT} 个 interval，对应 8x9 参数布局；"
            f"实际读取到 {len(cue_intervals)} 个 interval"
        )


# =========================
# GA 个体和操作
# =========================


def ensure_deap_types() -> None:
    """创建 DEAP 类型；重复导入或多脚本共存时保持幂等。"""
    if not hasattr(creator, "FitnessMinIntervalSampleFreq"):
        creator.create("FitnessMinIntervalSampleFreq", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualIntervalSampleFreq"):
        creator.create("IndividualIntervalSampleFreq", list, fitness=creator.FitnessMinIntervalSampleFreq)


def make_bounds(config: GAConfig) -> list[tuple[float, float]]:
    """生成 74 个参数的边界。"""
    return (
        [(0.0, 1.0) for _ in range(SAMPLE_PARAM_COUNT)]
        + [(config.scale_min, config.scale_max), (config.scale_fast_min, config.scale_fast_max)]
    )


def group_slice(interval_idx: int) -> slice:
    """返回一个 interval 对应 9 个 sample frequency 的切片。"""
    start = interval_idx * NEURON_TYPE_COUNT
    return slice(start, start + NEURON_TYPE_COUNT)


def normalize_interval_group(individual: list[float], interval_idx: int) -> None:
    """原地归一化一个 interval 内的 9 个 sample frequency。"""
    item_slice = group_slice(interval_idx)
    group = individual[item_slice]
    group_total = sum(group)
    if group_total <= 0.0:
        individual[item_slice] = [1.0 / NEURON_TYPE_COUNT for _ in range(NEURON_TYPE_COUNT)]
        return
    individual[item_slice] = [value / group_total for value in group]


def repair_individual(individual: list[float], bounds: list[tuple[float, float]]) -> None:
    """把个体修回边界内，并保证每个 interval 的 9 个 sample frequency 和为 1。"""
    for idx in range(SAMPLE_PARAM_COUNT):
        lower, upper = bounds[idx]
        individual[idx] = min(max(individual[idx], lower), upper)

    for interval_idx in range(INTERVAL_GROUP_COUNT):
        normalize_interval_group(individual, interval_idx)

    for idx in (SCALE_INDEX, SCALE_FAST_INDEX):
        lower, upper = bounds[idx]
        individual[idx] = min(max(individual[idx], lower), upper)


def random_individual(config: GAConfig, bounds: list[tuple[float, float]], warm_start: list[float] | None = None) -> list[float]:
    """生成一个 74 参数个体；有 warm start 时复制并修复约束。"""
    if warm_start is not None:
        individual = list(warm_start)
        if len(individual) != PARAM_COUNT:
            raise ValueError(f"warm start 个体长度应为 {PARAM_COUNT}，当前为 {len(individual)}")
        repair_individual(individual, bounds)
        return individual

    individual: list[float] = []
    for _ in range(INTERVAL_GROUP_COUNT):
        group = [random.uniform(config.sample_init_min, 1.0) for _ in range(NEURON_TYPE_COUNT)]
        group_total = sum(group)
        individual.extend([value / group_total for value in group])
    individual.append(random.uniform(config.scale_min, config.scale_max))
    individual.append(random.uniform(config.scale_fast_min, config.scale_fast_max))
    repair_individual(individual, bounds)
    return individual


def mutate_individual(individual: list[float], bounds: list[tuple[float, float]], config: GAConfig):
    """对 74 个参数做高斯变异，再修复分组归一化约束。"""
    for idx, (lower, upper) in enumerate(bounds):
        if random.random() < config.mutation_indpb:
            individual[idx] += random.gauss(0.0, config.mutation_scale * (upper - lower))
    repair_individual(individual, bounds)
    return (individual,)


def crossover_individual(ind1: list[float], ind2: list[float], bounds: list[tuple[float, float]], config: GAConfig):
    """对两个 74 参数个体做线性混合交叉，再修复约束。"""
    alpha = config.crossover_alpha
    for idx in range(PARAM_COUNT):
        value1 = ind1[idx]
        value2 = ind2[idx]
        ind1[idx] = alpha * value1 + (1.0 - alpha) * value2
        ind2[idx] = alpha * value2 + (1.0 - alpha) * value1
    repair_individual(ind1, bounds)
    repair_individual(ind2, bounds)
    return ind1, ind2


def constraint_penalty(individual: list[float], bounds: list[tuple[float, float]]) -> float:
    """保留原脚本的边界和分组和惩罚，用于防止异常个体进入选择。"""
    penalty = 0.0
    for idx, (lower, upper) in enumerate(bounds):
        if individual[idx] <= lower or individual[idx] >= upper:
            penalty += 100.0

    for interval_idx in range(INTERVAL_GROUP_COUNT):
        group_sum = sum(individual[group_slice(interval_idx)])
        if abs(group_sum - 1.0) > 1e-6:
            penalty += 1000.0 * abs(group_sum - 1.0)
    return penalty


def evaluate_global_individual(individual, objective: ObjectiveConfig, bounds: list[tuple[float, float]]):
    """DEAP 评估函数：全 session 共享一个 74 参数个体。"""
    repair_individual(individual, bounds)
    loss = global_interval_prediction_loss(individual, objective)
    if not np.isfinite(loss):
        loss = np.inf
    return (loss + constraint_penalty(individual, bounds),)


def evaluate_session_individual(individual, objective: ObjectiveConfig, bounds: list[tuple[float, float]]):
    """DEAP 评估函数：单 session 独立 74 参数个体。"""
    repair_individual(individual, bounds)
    loss = session_interval_prediction_loss(individual, objective)
    if not np.isfinite(loss):
        loss = np.inf
    return (loss + constraint_penalty(individual, bounds),)


def load_warm_start(path: Path | None, session_idx: int | None = None) -> list[float] | None:
    """读取可选 warm start 个体；支持 global 输出和 per-session 输出。"""
    if path is None:
        return None

    data = pd.read_pickle(path)
    if session_idx is not None and isinstance(data, dict) and "session_results" in data:
        for item in data["session_results"]:
            if int(item["session_idx"]) == session_idx:
                return list(item["best_individual"])
        return None
    if isinstance(data, dict) and "best_individual" in data:
        return list(data["best_individual"])
    raise ValueError(f"无法从 warm start 文件读取 best_individual: {path}")


# =========================
# GA 运行
# =========================


def run_ga(
    label: str,
    evaluate_func,
    objective: ObjectiveConfig,
    config: GAConfig,
    warm_start: list[float] | None = None,
) -> dict:
    """运行一次 74 参数 GA，返回 best individual、logbook 和配置。"""
    ensure_deap_types()
    bounds = make_bounds(config)

    toolbox = base.Toolbox()
    toolbox.register(
        "individual",
        tools.initIterate,
        creator.IndividualIntervalSampleFreq,
        partial(random_individual, config=config, bounds=bounds, warm_start=warm_start),
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate_func, objective=objective, bounds=bounds)
    toolbox.register("mutate", mutate_individual, bounds=bounds, config=config)
    toolbox.register("mate", crossover_individual, bounds=bounds, config=config)
    toolbox.register("select", tools.selTournament, tournsize=config.tournament_size)

    processes = multiprocessing.cpu_count() if config.processes == 0 else config.processes
    pool = None
    completed = False
    if processes == 1:
        toolbox.register("map", map)
        print(f"{label}: using single-process evaluation")
    else:
        print(f"{label}: using {processes} worker processes")
        pool = multiprocessing.Pool(processes=processes)
        toolbox.register("map", pool.map)

    try:
        population = toolbox.population(n=config.population_size)
        hall_of_fame = tools.HallOfFame(config.hall_of_fame_size)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)

        logbook = tools.Logbook()
        logbook.header = ["gen", "nevals", "min", "avg", "max"]

        print(f"{label}: population={config.population_size}, generations={config.generations}")
        fitnesses = toolbox.map(toolbox.evaluate, population)
        for individual, fitness in zip(population, fitnesses):
            individual.fitness.values = fitness
        hall_of_fame.update(population)

        for generation in range(1, config.generations + 1):
            offspring = toolbox.select(population, len(population))
            offspring = list(map(toolbox.clone, offspring))

            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < config.crossover_prob:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            for mutant in offspring:
                if random.random() < config.mutation_prob:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid_individuals = [individual for individual in offspring if not individual.fitness.valid]
            if invalid_individuals:
                fitnesses = toolbox.map(toolbox.evaluate, invalid_individuals)
                for individual, fitness in zip(invalid_individuals, fitnesses):
                    individual.fitness.values = fitness

            population[:] = offspring
            hall_of_fame.update(population)

            record = stats.compile(population)
            logbook.record(gen=generation, nevals=len(invalid_individuals), **record)

            should_print = config.print_every > 0 and generation % config.print_every == 0
            if should_print or generation == config.generations:
                best = hall_of_fame[0]
                print(f"{label}: gen={generation}, fitness={best.fitness.values[0]:.6f}, individual={list(best)}")

        best_individual = hall_of_fame[0]
        repair_individual(best_individual, bounds)
        best_fitness = best_individual.fitness.values[0]
        completed = True
        return {
            "best_individual": list(best_individual),
            "best_fitness": best_fitness,
            "hof": hall_of_fame,
            "logbook": logbook,
            "group_sums": [sum(best_individual[group_slice(idx)]) for idx in range(INTERVAL_GROUP_COUNT)],
            "ga_config": asdict(config),
            "objective_config": objective_to_dict(objective),
            "parameter_layout": "74 个参数：前 72 个是 8x9 sample frequency，后 2 个是 scale 和 scale_fast",
        }
    finally:
        if pool is not None:
            if completed:
                pool.close()
            else:
                pool.terminate()
            pool.join()


def run_global_fit(
    paths: InputPaths,
    target_curves: np.ndarray,
    config: GAConfig,
    warm_start: list[float] | None = None,
) -> dict:
    """全 session 共享一套 74 参数，运行一次 GA。"""
    random.seed(config.seed)
    np.random.seed(config.seed)
    objective = ObjectiveConfig(paths=paths, target_curves=target_curves, sample_multiplier=config.sample_multiplier)
    return run_ga("global-8x9", evaluate_global_individual, objective, config, warm_start=warm_start)


def run_per_session_fit(
    paths: InputPaths,
    target_curves: np.ndarray,
    config: GAConfig,
    session_indices: list[int] | None = None,
    warm_start_path: Path | None = None,
) -> dict:
    """逐 session 独立运行 GA；每个 session 都拟合自己的 74 参数。"""
    n_sessions = get_session_count(paths)
    selected_sessions = session_indices if session_indices is not None else list(range(n_sessions))

    session_results = []
    for session_idx in selected_sessions:
        session_config = replace(config, seed=config.seed + session_idx)
        random.seed(session_config.seed)
        np.random.seed(session_config.seed)
        objective = ObjectiveConfig(
            paths=paths,
            target_curves=target_curves,
            sample_multiplier=session_config.sample_multiplier,
            session_idx=session_idx,
        )
        warm_start = load_warm_start(warm_start_path, session_idx=session_idx)
        result = run_ga(
            f"session {session_idx}-8x9",
            evaluate_session_individual,
            objective,
            session_config,
            warm_start=warm_start,
        )
        result["session_idx"] = session_idx
        session_results.append(result)

    return {
        "session_results": session_results,
        "n_sessions": n_sessions,
        "selected_sessions": selected_sessions,
        "params_per_session": PARAM_COUNT,
        "sample_params_per_session": SAMPLE_PARAM_COUNT,
        "parameter_layout": "每个 session 独立拟合一次；每个 best_individual 都是 74 个参数",
    }


def objective_to_dict(objective: ObjectiveConfig) -> dict:
    """把 ObjectiveConfig 转成适合保存和查看的普通 dict。"""
    return {
        "mat_path": str(objective.paths.mat_path),
        "pseudo_params_path": str(objective.paths.pseudo_params_path),
        "target_curves": objective.target_curves.tolist(),
        "sample_multiplier": objective.sample_multiplier,
        "session_idx": objective.session_idx,
    }
