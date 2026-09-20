from itertools import product
import numpy as np
import pandas as pd
from scipy.io import loadmat
from Utils import read_data, get_temporal_kernel, simulate_single_trial
import matplotlib.pyplot as plt
from scipy.special import expit
from numba import jit
from copy import deepcopy
from multiprocessing import Pool
from functools import partial
from pathlib import Path
import tqdm
from deap import algorithms, base, creator, tools
import random

DEFAULT_PROCESSES = 200
DEFAULT_MAX_TASKS = None
DEFAULT_POPULATION_SIZE = 1500
DEFAULT_GENERATIONS = 1000
DEFAULT_OUTPUT = "data/pseudo_population_params.pkl"


# @jit(nopython=True)
def binary_cross_entropy_np(pred, target, eps=1e-12):
    pred = np.clip(pred, eps, 1. - eps)  # 防止 log(0)
    return - (target * np.log(pred) + (1 - target) * np.log(1 - pred)).mean()


# @jit(nopython=True)
def loss_function(params, true_data, times):
    f_tick, FR_baseline, A_cue, FR_action_peak, lambda_action, sigma_noise, T_threshold = params
    # Task conditions
    intervals = np.unique(true_data[:, -2])
    predicted_data = np.zeros((len(intervals), len(times)))
    behavior_pred = np.zeros(len(intervals))
    for i, interval in enumerate(intervals):
        FR, choice, outcome_ = simulate_single_trial(
            times=times,
            interval=interval,
            f_tick=f_tick,
            FR_baseline=FR_baseline,
            A_cue=A_cue,
            FR_action_peak=FR_action_peak,
            lambda_action=lambda_action,
            sigma_noise=sigma_noise,
            T_threshold=T_threshold,
            with_noise=False
                    )
        predicted_data[i] = FR
        behavior_pred[i] = choice
    behavior_true = true_data[:, -1]
    # behavior loss
    behavior_loss = binary_cross_entropy_np(behavior_pred, behavior_true)
    behavior_acc = (behavior_pred.round() == behavior_true).mean()
    w_behavior = 10000 * (1 + 0.5 * (0.8 - behavior_acc))

    # neural loss
    loss_total = 0
    num_total = 0
    for i, interval in enumerate(intervals):
        idx_ = np.searchsorted(times, interval) + 1
        idx_ = len(times)
        temp_true = true_data[i][:idx_]
        temp_predicted = predicted_data[i][:idx_]
        loss_total += np.sum((temp_true - temp_predicted) ** 2)
        num_total += idx_
    neural_loss = loss_total / num_total

    loss = w_behavior * behavior_loss + neural_loss
    return loss


def get_train_data():
    "构造训练数据集，每个session中根据每个pseudo neuron特点来选择对应的记录到的神经元，对其取均值来表示该pseudo neuron的平均反应"
    data = read_data()
    times = data[0]
    intervals = data[1]
    choice = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0] #每一列实际上的选择，0为<1.5, 前八个为小于1.5的interval连续排列两次，后八个类似
    firing_rate = data[2]
    train_data_sessions = []
    conditions = [[interval, choice] for interval, choice in zip(list(intervals) + list(intervals), choice)]
    for session_idx, session_data in enumerate(firing_rate):
        print(session_idx)
        session_data = session_data[:-1]
        session_data = [d for i, d in enumerate(session_data) if len(d) != 0]

        results = []
        for idx in range(len(intervals) + 1):
            choice = [0] * idx + [1] * (len(intervals) - idx) #构造每个pseudo neuron在八个条件下的选择
            temp_selected_data = []
            for i in range(len(intervals)):
                if choice[i] == 0 and i < 4:
                    index = i
                elif choice[i] == 1 and i < 4:
                    index = i + len(intervals)
                elif choice[i] == 0 and i >= 4:
                    index = i + len(intervals)
                elif choice[i] == 1 and i >= 4:
                    index = i
                if index < len(session_data):
                    temp = list(np.mean(session_data[index], axis=0))
                    temp = temp + conditions[index]
                    temp = np.array(temp).reshape(1, -1)
                    temp_selected_data.append(temp)
            results.append(np.concatenate(temp_selected_data))
        train_data_sessions.append(results)
    return train_data_sessions, times




def fitting(data):
    times, _, _ = read_data()
    # 参数定义
    params = ["f_tick", "FR_baseline", "A_cue", "FR_action_peak", "lambda_action",
              "sigma_noise", "T_threshold"]
    params_range = {
        "f_tick": [0.001, 2],
        "FR_baseline": [0.01, 4],
        "A_cue": [0.1, 3],
        "FR_action_peak": [5, 8],
        "lambda_action": [0.1, 3],
        "sigma_noise": [0.2, 0.5],
        "T_threshold": [2, 5]
    }
    np.random.seed(1234)
    random.seed(1234)

    # 遗传算法设置
    if hasattr(creator, "FitnessMin"):
        del creator.FitnessMin
    if hasattr(creator, "Individual"):
        del creator.Individual

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    # 定义参数生成函数 - 确保在范围内生成
    def generate_param(param_name):
        low, high = params_range[param_name]
        return random.uniform(low, high)

    # 注册遗传操作
    toolbox.register("attr_f_tick", generate_param, "f_tick")
    toolbox.register("attr_FR_baseline", generate_param, "FR_baseline")
    toolbox.register("attr_A_cue", generate_param, "A_cue")
    toolbox.register("attr_FR_action_peak", generate_param, "FR_action_peak")
    toolbox.register("attr_lambda_action", generate_param, "lambda_action")
    toolbox.register("attr_sigma_noise", generate_param, "sigma_noise")
    toolbox.register("attr_T_threshold", generate_param, "T_threshold")

    # 创建个体和种群
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     (toolbox.attr_f_tick, toolbox.attr_FR_baseline, toolbox.attr_A_cue, toolbox.attr_FR_action_peak,
                      toolbox.attr_lambda_action, toolbox.attr_sigma_noise,
                      toolbox.attr_T_threshold), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # 定义评估函数 - 添加边界检查和惩罚
    def evaluate(individual):
        # 检查并修正边界
        for i, param in enumerate(params):
            min_val, max_val = params_range[param]
            if individual[i] < min_val:
                individual[i] = min_val
            elif individual[i] > max_val:
                individual[i] = max_val

        # 计算损失
        loss = loss_function(np.array(individual), true_data=data, times=times)

        # 添加边界违规惩罚
        penalty = 0
        for i, param in enumerate(params):
            min_val, max_val = params_range[param]
            if individual[i] <= min_val or individual[i] >= max_val:
                penalty += 100  # 大惩罚值确保边界违规个体被淘汰

        total_loss = loss + penalty
        # print(
        #     f"Evaluating: {[x for x in individual]} -> Loss: {loss:.4f}, Penalty: {penalty}, Total: {total_loss:.4f}")
        return total_loss,

    toolbox.register("evaluate", evaluate)

    # 设置自定义变异函数 - 使用自适应变异
    def adaptive_mutate(individual, indpb=0.3):
        min_bounds = [params_range[p][0] for p in params]
        max_bounds = [params_range[p][1] for p in params]

        for i in range(len(individual)):
            if random.random() < indpb:
                # 自适应变异幅度
                range_size = max_bounds[i] - min_bounds[i]
                mutation_size = 0.1 * range_size

                # 应用变异并确保在边界内
                new_value = individual[i] + random.gauss(0, mutation_size)
                new_value = max(min_bounds[i], min(max_bounds[i], new_value))
                individual[i] = new_value
        return individual,

    toolbox.register("mutate", adaptive_mutate)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)  # 混合交叉
    toolbox.register("select", tools.selTournament, tournsize=3)  # 锦标赛选择

    # 运行遗传算法
    population = toolbox.population(n=DEFAULT_POPULATION_SIZE)
    hof = tools.HallOfFame(5)  # 保存前5个最佳个体
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # 自定义进化过程
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals', 'min', 'avg', 'max']

    print("Starting genetic algorithm optimization...")

    # 进化代数
    ngen = DEFAULT_GENERATIONS

    # 评估初始种群
    fitnesses = toolbox.map(toolbox.evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit

    # 更新名人堂
    hof.update(population)

    for gen in range(1, ngen + 1):
        # 选择下一代
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        # 交叉
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.7:  # 交叉概率
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        # 变异 - 使用自适应变异率
        mutpb = 0.3 * (1 - gen / ngen)  # 随代数减少变异率
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # 评估新个体
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        # 更新种群
        population[:] = offspring

        # 更新名人堂
        hof.update(population)

        # 记录统计信息
        record = stats.compile(population)
        logbook.record(gen=gen, nevals=len(invalid_ind), **record)

        # 输出当前代信息
        # print(f"Gen {gen}: Min={record['min']:.4f}, Avg={record['avg']:.4f}, Max={record['max']:.4f}")

        # 每代输出最佳个体
        best = hof[0]
        print(f"  Best: {[f'{x:.4f}' for x in best]}, Fitness={best.fitness.values[0]:.4f}")

    # 输出最佳结果
    print("\nOptimization completed!")
    valid_results = []
    for i, best in enumerate(hof):
        # 检查是否在边界内
        valid = True
        for j, param in enumerate(params):
            min_val, max_val = params_range[param]
            if best[j] < min_val or best[j] > max_val:
                valid = False
                break

        if valid:
            best_fitness = best.fitness.values[0]
            # print(f"Top {i + 1} Valid Params: {best}, Fitness: {best_fitness:.4f}")
            valid_results.append((best, best_fitness))

    if not valid_results:
        print("Warning: No valid parameters found in Hall of Fame!")
        # 尝试从最后种群中找到最佳有效个体
        best_valid = None
        best_fitness = float('inf')
        for ind in population:
            valid = True
            for j, param in enumerate(params):
                min_val, max_val = params_range[param]
                if ind[j] < min_val or ind[j] > max_val:
                    valid = False
                    break
            if valid and ind.fitness.values[0] < best_fitness:
                best_valid = ind
                best_fitness = ind.fitness.values[0]

        if best_valid:
            print(f"Best valid from population: {best_valid}, Fitness: {best_fitness:.4f}")
            valid_results.append((best_valid, best_fitness))
        else:
            print("No valid parameters found in entire population!")
            # 返回边界内的最佳个体（强制修正）
            best = hof[0]
            for j, param in enumerate(params):
                min_val, max_val = params_range[param]
                best[j] = max(min_val, min(max_val, best[j]))
            best_fitness = evaluate(best)[0]
            print(f"Using corrected best: {best}, Fitness: {best_fitness:.4f}")
            valid_results.append((best, best_fitness))

    # 保存结果
    results = {
        'best_individuals': [res[0] for res in valid_results],
        'fitnesses': [res[1] for res in valid_results],
        'logbook': logbook,
        'params_range': params_range
    }

    return results


def fitting_main():
    train_data_sessions, times = get_train_data()

    all_data = []
    keys = []
    for session_idx in range(len(train_data_sessions)):
        train_data_session = train_data_sessions[session_idx]
        for num in range(len(train_data_session)):
            all_data.append(train_data_session[num])
            keys.append([session_idx, num])

    if DEFAULT_MAX_TASKS is not None:
        all_data = all_data[:DEFAULT_MAX_TASKS]
        keys = keys[:DEFAULT_MAX_TASKS]
        print(f"Max tasks: {DEFAULT_MAX_TASKS}")

    if DEFAULT_PROCESSES == 1:
        results = list(map(fitting, all_data))
    else:
        with Pool(processes=DEFAULT_PROCESSES) as pool:
            results = list(pool.imap(fitting, all_data))

    print(results)
    fitting_result = []
    current_session_idx = None
    for (session_idx, _), result in zip(keys, results):
        if session_idx != current_session_idx:
            fitting_result.append([])
            current_session_idx = session_idx
        fitting_result[-1].append(result)
    print(len(results), len(all_data))
    Path(DEFAULT_OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(fitting_result, DEFAULT_OUTPUT)


if __name__ == '__main__':
    fitting_main()
