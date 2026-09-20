"""sample frequency JIT 训练的公共实现。

这个模块只放通用逻辑：
- 数据读取和缓存；
- numba 加速的 choice/loss 计算；
- DEAP 遗传算法的个体、变异、交叉、评估和运行循环；
- 命令行参数转换。

两个入口脚本分别决定是“全 session 共享一套参数”，还是“每个 session 独立拟合一套参数”。
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from deap import base, creator, tools
from numba import njit
from scipy.io import loadmat


# =========================
# 模型结构常量
# =========================

SAMPLE_PARAM_COUNT = 9
SCALE_PARAM_COUNT = 2
PARAM_COUNT = SAMPLE_PARAM_COUNT + SCALE_PARAM_COUNT
SCALE_INDEX = SAMPLE_PARAM_COUNT
SCALE_FAST_INDEX = SAMPLE_PARAM_COUNT + 1

# 原 Utils.get_temporal_kernel 中写死的 cue spline。JIT loss 只需要决策点的值，
# 因此这里直接保留相同 kernel 常量，避免每次 trial 构造完整卷积数组。
CUE_SPLINE = np.array(
    [
        0.0,
        0.026131999,
        0.094906174,
        0.191889786,
        0.302650102,
        0.412754384,
        0.507769896,
        0.573263903,
        0.596464253,
        0.579052032,
        0.530150204,
        0.458943239,
        0.374615605,
        0.286351771,
        0.203336203,
        0.13450736,
        0.083145407,
        0.046872224,
        0.023063676,
        0.009095631,
        0.002343953,
        0.000184509,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)


# =========================
# 配置对象
# =========================


@dataclass(frozen=True)
class InputPaths:
    """训练输入文件路径。"""

    mat_path: Path
    pseudo_params_path: Path


@dataclass(frozen=True)
class GAConfig:
    """遗传算法和随机模拟配置。"""

    population_size: int
    generations: int
    processes: int
    seed: int = 1234
    sample_multiplier: int = 100
    sample_init_min: float = 0.01
    crossover_prob: float = 0.7
    mutation_prob: float = 0.3
    mutation_indpb: float = 0.3
    mutation_scale: float = 0.1
    crossover_alpha: float = 0.5
    tournament_size: int = 3
    hall_of_fame_size: int = 5
    print_every: int = 1
    scale_min: float = 0.6
    scale_max: float = 1.0
    scale_fast_min: float = 1.0
    scale_fast_max: float = 1.5


@dataclass(frozen=True)
class ObjectiveConfig:
    """loss 计算所需的不可变上下文。"""

    paths: InputPaths
    target_curves: np.ndarray
    sample_multiplier: int
    session_idx: int | None = None


@dataclass(frozen=True)
class DataCache:
    """JIT 核心可直接使用的纯 numpy 数据。"""

    times: np.ndarray
    cue_intervals: np.ndarray
    neuron_params: np.ndarray
    session_indices: np.ndarray
    neuron_indices: np.ndarray
    n_sessions: int


_DATA_CACHE: dict[tuple[str, str], DataCache] = {}


# =========================
# 数据加载
# =========================


def load_data_cache(paths: InputPaths) -> DataCache:
    """读取 MAT 和 pseudo population 参数，并在进程内缓存为 numpy 数组。"""
    cache_key = (str(paths.mat_path.resolve()), str(paths.pseudo_params_path.resolve()))
    cached = _DATA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    mat_data = loadmat(paths.mat_path)
    times = np.asarray(mat_data["time"].reshape(-1), dtype=np.float64)
    cue_intervals = np.asarray(mat_data["CueInterval_type"].reshape(-1), dtype=np.float64)
    fitting_results = pd.read_pickle(paths.pseudo_params_path)

    neuron_params: list[list[float]] = []
    session_indices: list[int] = []
    neuron_indices: list[int] = []
    for session_idx, fitting_result in enumerate(fitting_results):
        for neuron_idx, neuron_result in enumerate(fitting_result):
            params = list(neuron_result["best_individuals"][0])
            neuron_params.append(params[:7])
            session_indices.append(session_idx)
            neuron_indices.append(neuron_idx)

    cache = DataCache(
        times=times,
        cue_intervals=cue_intervals,
        neuron_params=np.asarray(neuron_params, dtype=np.float64),
        session_indices=np.asarray(session_indices, dtype=np.int64),
        neuron_indices=np.asarray(neuron_indices, dtype=np.int64),
        n_sessions=len(fitting_results),
    )
    _DATA_CACHE[cache_key] = cache
    return cache


def get_session_count(paths: InputPaths) -> int:
    """返回 pseudo population 参数中的 session 数量。"""
    return load_data_cache(paths).n_sessions


# =========================
# JIT 核心
# =========================


@njit(cache=True)
def _searchsorted_left(values, target):
    """numba 版本 searchsorted，等价于 np.searchsorted 默认 left 行为。"""
    left = 0
    right = len(values)
    while left < right:
        mid = (left + right) // 2
        if values[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left


@njit(cache=True)
def _cue_kernel_value_at_decision(idx_cue1, idx_cue2):
    """计算 cue kernel 在决策点 idx_cue2 的卷积值。"""
    value = 0.0
    lag_from_cue1 = idx_cue2 - idx_cue1
    if 0 <= lag_from_cue1 < len(CUE_SPLINE):
        value += CUE_SPLINE[lag_from_cue1]
    value += CUE_SPLINE[0]
    return value


@njit(cache=True)
def _simulate_choice_jit(
    times,
    interval,
    f_tick,
    a_cue,
    fr_action_peak,
    lambda_action,
    sigma_noise,
    fr_baseline,
    t_threshold,
):
    """只模拟 loss 需要的 choice，不生成完整 firing-rate trace。"""
    t_cue = interval
    idx_cue1 = _searchsorted_left(times, 0.0)
    idx_cue2 = _searchsorted_left(times, t_cue)

    accumulator = f_tick * (idx_cue2 - idx_cue1 + 1)
    cue_value = _cue_kernel_value_at_decision(idx_cue1, idx_cue2)
    fr_without_action = fr_baseline + accumulator + a_cue * cue_value

    delta_t_action = np.random.uniform(0.4, 0.7)
    t_action = t_cue + delta_t_action
    action_at_decision = (
        (fr_action_peak - fr_without_action)
        / (t_action - t_cue)
        * (times[idx_cue2] - t_cue)
    )

    _ = lambda_action
    decision_value = fr_without_action + action_at_decision + np.random.normal(0.0, sigma_noise)
    if decision_value > t_threshold:
        return 1.0
    return 0.0


# @njit(cache=True)
def _global_loss_core(params, targets, times, cue_intervals, neuron_params, neuron_indices, sample_multiplier):
    """全 session 汇总拟合：所有 session 共享同一个 11 参数个体。"""
    n_intervals = len(cue_intervals)
    choices_off_sum = np.zeros(n_intervals)
    choices_on_sum = np.zeros(n_intervals)
    choices_fast_sum = np.zeros(n_intervals)
    choice_counts = np.zeros(n_intervals)

    scale = params[SCALE_INDEX]
    scale_fast = params[SCALE_FAST_INDEX]

    for row_idx in range(neuron_params.shape[0]):
        neuron_idx = neuron_indices[row_idx]
        if neuron_idx < 0 or neuron_idx >= SAMPLE_PARAM_COUNT:
            continue

        f_tick = neuron_params[row_idx, 0]
        fr_baseline = neuron_params[row_idx, 1]
        a_cue = neuron_params[row_idx, 2]
        fr_action_peak = neuron_params[row_idx, 3]
        lambda_action = neuron_params[row_idx, 4]
        sigma_noise = neuron_params[row_idx, 5]
        t_threshold = neuron_params[row_idx, 6]
        num_sample = int(params[neuron_idx] * sample_multiplier)

        for int_idx in range(n_intervals):
            interval = cue_intervals[int_idx]
            for _ in range(num_sample):
                choices_off_sum[int_idx] += _simulate_choice_jit(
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
                choices_on_sum[int_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale,
                    a_cue * scale,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_fast_sum[int_idx] += _simulate_choice_jit(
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
                choice_counts[int_idx] += 1.0

    return _choice_loss_from_sums(choices_off_sum, choices_on_sum, choices_fast_sum, choice_counts, targets)


@njit(cache=True)
def _session_loss_core(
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
    """单 session 拟合：只使用目标 session 的神经元和一个 11 参数个体。"""
    n_intervals = len(cue_intervals)
    choices_off_sum = np.zeros(n_intervals)
    choices_on_sum = np.zeros(n_intervals)
    choices_fast_sum = np.zeros(n_intervals)
    choice_counts = np.zeros(n_intervals)

    scale = params[SCALE_INDEX]
    scale_fast = params[SCALE_FAST_INDEX]

    for row_idx in range(neuron_params.shape[0]):
        if session_indices[row_idx] != target_session_idx:
            continue

        neuron_idx = neuron_indices[row_idx]
        if neuron_idx < 0 or neuron_idx >= SAMPLE_PARAM_COUNT:
            continue

        f_tick = neuron_params[row_idx, 0]
        fr_baseline = neuron_params[row_idx, 1]
        a_cue = neuron_params[row_idx, 2]
        fr_action_peak = neuron_params[row_idx, 3]
        lambda_action = neuron_params[row_idx, 4]
        sigma_noise = neuron_params[row_idx, 5]
        t_threshold = neuron_params[row_idx, 6]
        num_sample = int(params[neuron_idx] * sample_multiplier)

        for int_idx in range(n_intervals):
            interval = cue_intervals[int_idx]
            for _ in range(num_sample):
                choices_off_sum[int_idx] += _simulate_choice_jit(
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
                choices_on_sum[int_idx] += _simulate_choice_jit(
                    times,
                    interval,
                    f_tick * scale,
                    a_cue * scale,
                    fr_action_peak,
                    lambda_action,
                    sigma_noise,
                    fr_baseline,
                    t_threshold,
                )
                choices_fast_sum[int_idx] += _simulate_choice_jit(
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
                choice_counts[int_idx] += 1.0

    return _choice_loss_from_sums(choices_off_sum, choices_on_sum, choices_fast_sum, choice_counts, targets)


@njit(cache=True)
def _choice_loss_from_sums(choices_off_sum, choices_on_sum, choices_fast_sum, choice_counts, targets):
    """由每个 interval 的 choice 累加值计算三条目标曲线的平方误差。"""
    loss = 0.0
    for int_idx in range(len(choice_counts)):
        if choice_counts[int_idx] == 0.0:
            return np.nan
        choices_off_mean = choices_off_sum[int_idx] / choice_counts[int_idx]
        choices_on_mean = choices_on_sum[int_idx] / choice_counts[int_idx]
        choices_fast_mean = choices_fast_sum[int_idx] / choice_counts[int_idx]
        loss += (choices_off_mean - targets[0, int_idx]) ** 2
        loss += (choices_on_mean - targets[1, int_idx]) ** 2
        loss += (choices_fast_mean - targets[2, int_idx]) ** 2
    return loss


def global_prediction_loss(params: Iterable[float], objective: ObjectiveConfig) -> float:
    """计算全 session 共享参数的 JIT loss。"""
    cache = load_data_cache(objective.paths)
    return float(
        _global_loss_core(
            np.asarray(params, dtype=np.float64),
            objective.target_curves,
            cache.times,
            cache.cue_intervals,
            cache.neuron_params,
            cache.neuron_indices,
            objective.sample_multiplier,
        )
    )


def session_prediction_loss(params: Iterable[float], objective: ObjectiveConfig) -> float:
    """计算单个 session 的 JIT loss。"""
    if objective.session_idx is None:
        raise ValueError("session_prediction_loss 需要设置 session_idx")

    cache = load_data_cache(objective.paths)
    if objective.session_idx < 0 or objective.session_idx >= cache.n_sessions:
        raise ValueError(f"session_idx 超出范围: {objective.session_idx}; n_sessions={cache.n_sessions}")

    return float(
        _session_loss_core(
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


# =========================
# GA 个体和操作
# =========================


def ensure_deap_types() -> None:
    """创建 DEAP 需要的 Fitness 和 Individual 类型；重复导入时保持幂等。"""
    if not hasattr(creator, "FitnessMinSampleFreq"):
        creator.create("FitnessMinSampleFreq", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualSampleFreq"):
        creator.create("IndividualSampleFreq", list, fitness=creator.FitnessMinSampleFreq)


def make_bounds(config: GAConfig) -> list[tuple[float, float]]:
    """生成 11 个参数的边界：9 个采样频率 + scale + scale_fast。"""
    return (
        [(0.0, 1.0) for _ in range(SAMPLE_PARAM_COUNT)]
        + [(config.scale_min, config.scale_max), (config.scale_fast_min, config.scale_fast_max)]
    )


def normalize_sample_params(individual: list[float]) -> None:
    """原地归一化前 9 个 sample frequency 参数。"""
    sample_total = sum(individual[:SAMPLE_PARAM_COUNT])
    if sample_total <= 0.0:
        uniform_value = 1.0 / SAMPLE_PARAM_COUNT
        individual[:SAMPLE_PARAM_COUNT] = [uniform_value for _ in range(SAMPLE_PARAM_COUNT)]
        return
    individual[:SAMPLE_PARAM_COUNT] = [value / sample_total for value in individual[:SAMPLE_PARAM_COUNT]]


def repair_individual(individual: list[float], bounds: list[tuple[float, float]]) -> None:
    """把个体修回边界内，并保证 sample frequency 归一化。"""
    for idx in range(SAMPLE_PARAM_COUNT):
        lower, upper = bounds[idx]
        individual[idx] = min(max(individual[idx], lower), upper)
    normalize_sample_params(individual)

    for idx in (SCALE_INDEX, SCALE_FAST_INDEX):
        lower, upper = bounds[idx]
        individual[idx] = min(max(individual[idx], lower), upper)


def random_individual(config: GAConfig, bounds: list[tuple[float, float]], warm_start: list[float] | None = None) -> list[float]:
    """生成一个 11 参数个体；如果提供 warm start，则复制 warm start。"""
    if warm_start is not None:
        individual = list(warm_start)
        if len(individual) != PARAM_COUNT:
            raise ValueError(f"warm start 个体长度应为 {PARAM_COUNT}，当前为 {len(individual)}")
        repair_individual(individual, bounds)
        return individual

    sample_params = [random.uniform(config.sample_init_min, 1.0) for _ in range(SAMPLE_PARAM_COUNT)]
    individual = list(sample_params)
    normalize_sample_params(individual)
    individual.append(random.uniform(config.scale_min, config.scale_max))
    individual.append(random.uniform(config.scale_fast_min, config.scale_fast_max))
    repair_individual(individual, bounds)
    return individual


def mutate_individual(individual: list[float], bounds: list[tuple[float, float]], config: GAConfig):
    """对 11 个参数做高斯变异，并修复约束。"""
    for idx, (lower, upper) in enumerate(bounds):
        if random.random() < config.mutation_indpb:
            individual[idx] += random.gauss(0.0, config.mutation_scale * (upper - lower))
    repair_individual(individual, bounds)
    return (individual,)


def crossover_individual(ind1: list[float], ind2: list[float], bounds: list[tuple[float, float]], config: GAConfig):
    """对两个个体做线性混合交叉，并修复约束。"""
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
    """保留原脚本风格的边界和归一化惩罚。"""
    penalty = 0.0
    for idx, (lower, upper) in enumerate(bounds):
        if individual[idx] <= lower or individual[idx] >= upper:
            penalty += 100.0

    sample_sum = sum(individual[:SAMPLE_PARAM_COUNT])
    if abs(sample_sum - 1.0) > 1e-6:
        penalty += 1000.0 * abs(sample_sum - 1.0)
    return penalty


def evaluate_global_individual(individual, objective: ObjectiveConfig, bounds: list[tuple[float, float]]):
    """DEAP 评估函数：全 session 共享参数。"""
    repair_individual(individual, bounds)
    loss = global_prediction_loss(individual, objective)
    if not np.isfinite(loss):
        loss = np.inf
    return (loss + constraint_penalty(individual, bounds),)


def evaluate_session_individual(individual, objective: ObjectiveConfig, bounds: list[tuple[float, float]]):
    """DEAP 评估函数：单 session 独立参数。"""
    repair_individual(individual, bounds)
    loss = session_prediction_loss(individual, objective)
    if not np.isfinite(loss):
        loss = np.inf
    return (loss + constraint_penalty(individual, bounds),)


def load_warm_start(path: Path | None, session_idx: int | None = None) -> list[float] | None:
    """从可选 pickle 中读取 warm start 个体。默认不使用。"""
    if path is None:
        return None

    data = pd.read_pickle(path)
    if session_idx is not None and isinstance(data, dict) and "session_results" in data:
        return list(data["session_results"][session_idx]["best_individual"])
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
    """运行一次 11 参数 GA，返回 best individual、logbook 和配置。"""
    ensure_deap_types()
    bounds = make_bounds(config)

    toolbox = base.Toolbox()
    toolbox.register(
        "individual",
        tools.initIterate,
        creator.IndividualSampleFreq,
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
            "sample_frequency_sum": sum(best_individual[:SAMPLE_PARAM_COUNT]),
            "ga_config": asdict(config),
            "objective_config": objective_to_dict(objective),
            "parameter_layout": "11 个参数：前 9 个是 sample frequency，后 2 个是 scale 和 scale_fast",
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
    """全 session 共享一套 11 参数，运行一次 GA。"""
    random.seed(config.seed)
    np.random.seed(config.seed)
    objective = ObjectiveConfig(paths=paths, target_curves=target_curves, sample_multiplier=config.sample_multiplier)
    return run_ga("global", evaluate_global_individual, objective, config, warm_start=warm_start)


def run_per_session_fit(
    paths: InputPaths,
    target_curves: np.ndarray,
    config: GAConfig,
    session_indices: list[int] | None = None,
    warm_start_path: Path | None = None,
) -> dict:
    """逐 session 独立运行 GA；每个 session 都重新初始化种群和随机种子。"""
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
            f"session {session_idx}",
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
        "parameter_layout": "每个 session 独立拟合一次；每个 best_individual 都是 11 个参数",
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


def save_pickle(result: dict, output_path: Path) -> None:
    """保存结果 pickle，并自动创建父目录。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, output_path)


# =========================
# 参数转换和配置构造
# =========================


def parse_float_vector(text: str, expected_len: int, name: str) -> tuple[float, ...]:
    """解析逗号分隔的浮点数组，用于从命令行覆盖目标曲线。"""
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if len(values) != expected_len:
        raise argparse.ArgumentTypeError(f"{name} 需要 {expected_len} 个数值，当前是 {len(values)} 个")
    return values


def parse_session_indices(text: str | None, n_sessions: int) -> list[int]:
    """解析 session 选择参数，支持 '0,2,5' 或 '0-3,7'。"""
    if text is None or text.strip() == "":
        return list(range(n_sessions))

    selected: list[int] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            selected.extend(range(start, end + 1))
        else:
            selected.append(int(item))

    invalid = [idx for idx in selected if idx < 0 or idx >= n_sessions]
    if invalid:
        raise ValueError(f"session 索引超出范围: {invalid}; n_sessions={n_sessions}")
    return selected


def config_from_args(args: argparse.Namespace) -> GAConfig:
    """从 argparse 结果构造 GAConfig。"""
    return GAConfig(
        population_size=args.population_size,
        generations=args.generations,
        processes=args.processes,
        seed=args.seed,
        sample_multiplier=args.sample_multiplier,
        sample_init_min=args.sample_init_min,
        crossover_prob=args.crossover_prob,
        mutation_prob=args.mutation_prob,
        mutation_indpb=args.mutation_indpb,
        mutation_scale=args.mutation_scale,
        crossover_alpha=args.crossover_alpha,
        tournament_size=args.tournament_size,
        hall_of_fame_size=args.hof_size,
        print_every=args.print_every,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        scale_fast_min=args.scale_fast_min,
        scale_fast_max=args.scale_fast_max,
    )


def paths_from_args(args: argparse.Namespace) -> InputPaths:
    """从 argparse 结果构造输入路径。"""
    return InputPaths(mat_path=args.mat_path, pseudo_params_path=args.pseudo_params_path)


def targets_from_args(args: argparse.Namespace) -> np.ndarray:
    """从 argparse 结果构造目标曲线数组。"""
    return np.asarray([args.target_control, args.target_inhibition, args.target_activation], dtype=np.float64)
