import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from scipy.stats import norm
from Utils import read_data,plot_da_curver,plot_da_curver_combine
from scipy.integrate import quad
from scipy.io import loadmat
import numpy as np
import random
from deap import base, creator, tools
import multiprocessing
import matplotlib.pyplot as plt


def get_estimated_time():
    "Get estimated time for each interval under correct and error conditions"

    correct_values = np.array([[1, 1, 1, 1, 0, 0, 0, 0],
                               [1, 1, 1, 1, 0, 0, 0, 1],
                               [1, 1, 1, 1, 0, 0, 1, 1],
                               [1, 1, 1, 1, 0, 1, 1, 1],
                               [1, 1, 1, 1, 1, 1, 1, 1],
                               [1, 1, 1, 0, 1, 1, 1, 1],
                               [1, 1, 0, 0, 1, 1, 1, 1],
                               [1, 0, 0, 0, 1, 1, 1, 1],
                               [0, 0, 0, 0, 1, 1, 1, 1]])
    Tthresh_left = 1.5
    Tthresh_right = 1.5
    intervals = np.array([0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4])
    # Calculate estimated_subjective_time

    estimated_subjective_time = np.zeros((9, 8))
    
    for i in range(9):
        if i == 4:
            estimated_subjective_time[i] = intervals
            continue
        if i < 4:
            index = np.where(correct_values[i] == 0)[-1][-1]
        else:
            index = np.where(correct_values[i] == 0)[-1][0]
        Tthresh = Tthresh_left if index >= 4 else Tthresh_right
        Tcue_star = intervals[index]

        for j in range(len(correct_values[i])):
            T_cue = intervals[j]

            if T_cue <= Tcue_star:
                estimated_subjective_time[i, j] = T_cue / Tcue_star * Tthresh
            else:
                estimated_subjective_time[i, j] = T_cue / Tcue_star * Tthresh
    
    #####Read STN Neural population data#######
    result = pd.read_pickle("./data/sample_freq.pkl")
    params = list(result["best_individual"])
    p = np.array(params)[:72].reshape(8, 9)

    estimated_time_correct = []
    estimated_time_wrong = []
    intervals = [0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4]
    for i, interval in enumerate(intervals):
        numerator_correct = [p[i][_] * correct_values[_][i] * estimated_subjective_time[_][i] for _ in range(len(p[i]))]
        denominator_correct = [p[i][_] * correct_values[_][i] for _ in range(len(p[i]))]
        estimated_time_correct.append(np.sum(numerator_correct) / np.sum(denominator_correct))

        numerator_wrong = [p[i][_] * (1 - correct_values[_][i]) * estimated_subjective_time[_][i] for _ in
                           range(len(p[i]))]
        denominator_wrong = [p[i][_] * (1 - correct_values[_][i]) for _ in range(len(p[i]))]

        estimated_time_wrong.append(np.sum(numerator_wrong) / np.sum(denominator_wrong))
    return estimated_time_correct, estimated_time_wrong


# Define E(t)
def E(t, Tcue, sigma):
    vals = [norm.pdf(t, loc=mu, scale=sigma) for mu in Tcue]
    return np.mean(vals)


# Define Hazard rate H(t)
def H(t, Tcue, sigma):
    # numerator
    et = E(t, Tcue, sigma=sigma)
    # denominator
    integral, _ = quad(lambda tau: E(tau, Tcue, sigma=sigma), 0, t)
    denom = 1 - integral
    return et / denom if denom > 0 else np.inf


# Gaussian kernel
def K(t, sigma_K=0.1):
    return 1 / (np.sqrt(2 * np.pi) * sigma_K) * np.exp(-t ** 2 / (2 * sigma_K ** 2))


# D_trial(t)
def D_trial(t, t_hat, S_hat, sigma_K=0.1):
    return S_hat * K(t - t_hat, sigma_K=sigma_K)


def DA_model(estimated_t, ws, sigma=0.15):
    intervals = np.array([0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4])
    H_t = H(estimated_t, intervals, sigma)
    if H_t == 0:
        return None
    return ws / H_t


def loss(params):
    ws, sigma, sigma_K, c = params
    beta = 1
    path = "../DA/dopamineData_peakB.mat"
    data = loadmat(path)
    psth_correct_all = data["psth_correct_all"]
    psth_error_all = data["psth_error_all"]

    ts, intervals, _ = read_data()

    estimated_time_correct, estimated_time_wrong = get_estimated_time()
    DA_correct = []
    DA_wrong = []
    for i in range(len(estimated_time_correct)):
        da_c = DA_model(estimated_time_correct[i], ws=ws, sigma=sigma)
        da_w = DA_model(estimated_time_wrong[i], ws=ws, sigma=sigma)
        if da_c is None or da_w is None:
            return 10000000
        DA_correct.append(da_c)
        DA_wrong.append(da_w)

    predicted_correct = []
    predicted_error = []
    for i in range(len(DA_correct)):
        t_hat = intervals[i]
        S_hat = DA_correct[i]
        D_vals = D_trial(ts, t_hat * beta + c, S_hat, sigma_K=sigma_K)
        predicted_correct.append(D_vals)
        S_hat = DA_wrong[i]
        D_vals = D_trial(ts, t_hat * beta + c, S_hat, sigma_K=sigma_K)
        predicted_error.append(D_vals)
    predicted_correct = np.array(predicted_correct)
    predicted_error = np.array(predicted_error)

    predicted = np.concatenate([predicted_correct, predicted_error], axis=0)
    psth = np.concatenate([psth_correct_all, psth_error_all])

    l = 0
    for i in range(2 * len(intervals)):
        index = np.argmax(psth[i])
        # index=np.searchsorted(ts,intervals[i]*beta+c)
        pre = max(0, index - 5)
        post = min(len(ts), index + 5)
        l += np.sum((predicted[i][pre:post] - psth[i][pre:post]) ** 2)
    l = l / (5 * len(intervals) * 2 * 2)
    return l

#################### Genetic algorithm optimization ###################

np.random.seed(1234)
random.seed(1234)

if hasattr(creator, "FitnessMin"):
    del creator.FitnessMin
if hasattr(creator, "Individual"):
    del creator.Individual

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()

params_range = {
    "param1": (1, 10),  
    "param2": (0.001, 0.5), 
    "param3": (0.001, 0.5),  
    "param4": (0, 3)  
}


def generate_param1():
    return random.randint(params_range["param1"][0], params_range["param1"][1])


def generate_param2():
    return random.uniform(params_range["param2"][0], params_range["param2"][1])


def generate_param3():
    return random.uniform(params_range["param3"][0], params_range["param3"][1])


def generate_param4():
    return random.uniform(params_range["param4"][0], params_range["param4"][1])


def generate_param5():
    return random.uniform(params_range["param5"][0], params_range["param5"][1])


toolbox.register("attr_param1", generate_param1)
toolbox.register("attr_param2", generate_param2)
toolbox.register("attr_param3", generate_param3)
toolbox.register("attr_param4", generate_param4)

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_param1, toolbox.attr_param2, toolbox.attr_param3, toolbox.attr_param4), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)


def evaluate(individual):
    """
    Evaluation function, calculate fitness of the individual
    """
    for i, (param_name, (min_val, max_val)) in enumerate(params_range.items()):
        if individual[i] < min_val:
            individual[i] = min_val
        elif individual[i] > max_val:
            individual[i] = max_val

    try:
        loss_value = loss(individual)
    except Exception as e:
        print(f"Error in loss calculation: {e}")
        loss_value = 1e10

    penalty = 0
    for i, (param_name, (min_val, max_val)) in enumerate(params_range.items()):
        if individual[i] <= min_val or individual[i] >= max_val:
            penalty += 100  

    total_loss = loss_value + penalty
    return total_loss,


# Register evaluation function
toolbox.register("evaluate", evaluate)


# Set custom mutation function
def adaptive_mutate(individual, indpb=0.3):
    min_bounds = [params_range[p][0] for p in ["param1", "param2", "param3", "param4"]]
    max_bounds = [params_range[p][1] for p in ["param1", "param2", "param3", "param4"]]

    for i in range(len(individual)):
        if random.random() < indpb:
            range_size = max_bounds[i] - min_bounds[i]
            mutation_size = 0.1 * range_size

            if i == 0:  
                mutation = random.randint(-int(mutation_size), int(mutation_size))
                new_value = int(individual[i] + mutation)
            else:  
                mutation = random.gauss(0, mutation_size)
                new_value = individual[i] + mutation

            new_value = max(min_bounds[i], min(max_bounds[i], new_value))
            individual[i] = new_value
    return individual,


toolbox.register("mutate", adaptive_mutate)
toolbox.register("mate", tools.cxBlend, alpha=0.5)  # 混合交叉
toolbox.register("select", tools.selTournament, tournsize=3)  # 锦标赛选择


# Setup parallel processing
def setup_parallel():
    """Setup parallel evaluation"""
    # Get number of CPU cores, leave one for system
    n_cores = max(1, multiprocessing.cpu_count() - 1)
    # n_cores=1
    print(f"Using {n_cores} CPU cores for parallel evaluation")

    pool = multiprocessing.Pool(processes=n_cores)
    toolbox.register("map", pool.map)
    return pool


# Main optimization function
def run_genetic_algorithm():
    pool = setup_parallel()

    try:
        population_size = 1000
        population = toolbox.population(n=population_size)
        hof = tools.HallOfFame(5)  

        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)
        stats.register("std", np.std)

        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals', 'min', 'avg', 'max', 'std']

        print("Starting parallel genetic algorithm optimization...")
        print(f"Population size: {population_size}")
        print(f"Parameter ranges: {params_range}")

        print("Evaluating initial population...")
        fitnesses = toolbox.map(toolbox.evaluate, population)
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        hof.update(population)

        record = stats.compile(population)
        logbook.record(gen=0, nevals=len(population), **record)
        best = hof[0]
        print(f"  Best: {[f'{x:.4f}' for x in best]}, Fitness={best.fitness.values[0]:.4f}")

        # Number of generations
        ngen = 200

        # Evolution loop
        for gen in range(1, ngen + 1):
            # Select next generation
            offspring = toolbox.select(population, len(population))
            offspring = list(map(toolbox.clone, offspring))

            # Crossover
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.7:  # 交叉概率
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            # Mutation
            for mutant in offspring:
                if random.random() < 0.3:  # 变异概率
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Evaluate new individuals (parallel)
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            if invalid_ind:
                fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
                for ind, fit in zip(invalid_ind, fitnesses):
                    ind.fitness.values = fit

            # 更新种群
            population[:] = offspring

            # Update population
            hof.update(population)

            # Record stats
            record = stats.compile(population)
            logbook.record(gen=gen, nevals=len(invalid_ind), **record)

            # Print current generation info
            best = hof[0]
            print(f"  Best: {[f'{x:.4f}' for x in best]}, Fitness={best.fitness.values[0]:.4f}")

        # Output best result
        print("\nOptimization completed!")
        best_individual = hof[0]
        best_fitness = best_individual.fitness.values[0]

        for i, (param_name, (min_val, max_val)) in enumerate(params_range.items()):
            best_individual[i] = max(min_val, min(max_val, best_individual[i]))

        print(f"Best fitness: {best_fitness:.8f}")
        print(f"Best parameters:")
        for i, (param_name, (min_val, max_val)) in enumerate(params_range.items()):
            print(f"  {param_name}: {best_individual[i]:.6f} (range: [{min_val}, {max_val}])")

        return {
            'best_individual': best_individual,
            'best_fitness': best_fitness,
            'hof': hof,
            'logbook': logbook,
            'population': population
        }

    except Exception as e:
        print(f"Error during optimization: {e}")
        raise

    finally:
        pool.close()
        pool.join()
        print("Parallel pool closed")


def plot():
    params = pd.read_pickle("data/DA_learned_sample_freq.pkl")["best_individual"]
    ws, sigma, sigma_K, c = params
    beta = 1
    estimated_time_correct, estimated_time_wrong = get_estimated_time()
    intervals = np.array([0.6, 1.05, 1.26, 1.38, 1.62, 1.74, 1.95, 2.4])
    DA_correct = []
    DA_wrong = []
    for i in range(len(estimated_time_correct)):
        da_c = DA_model(estimated_time_correct[i], ws=ws, sigma=sigma)
        da_w = DA_model(estimated_time_wrong[i], ws=ws, sigma=sigma)
        DA_correct.append(da_c)
        DA_wrong.append(da_w)

    times, _, _ = read_data()

    path = "../DA/dopamineData_peakB.mat"
    data = loadmat(path)
    psth_correct_all = data["psth_correct_all"]
    psth_error_all = data["psth_error_all"]

    ts = times
    predicted_correct = []
    predicted_error = []
    for i in range(len(DA_correct)):
        S_hat = DA_correct[i]
        t_hat = intervals[i]
        D_vals = D_trial(ts, t_hat * beta + c, S_hat, sigma_K=sigma_K)
        predicted_correct.append(D_vals)
        S_hat = DA_wrong[i]
        t_hat = intervals[i]
        D_vals = D_trial(ts, t_hat * beta + c, S_hat, sigma_K=sigma_K)
        predicted_error.append(D_vals)

    plot_da_curver_combine(times, intervals, predicted_correct, predicted_error, psth_correct_all, psth_error_all,save_path="learned_sample_freq_combine.pdf")
    plot_da_curver(times, intervals, predicted_correct, predicted_error, psth_correct_all, psth_error_all,save_path="learned_sample_freq.pdf")

# Main
if __name__ == "__main__":
    # Run genetic algorithm
    # ga_results = run_genetic_algorithm()
    # pd.to_pickle(ga_results, "data/DA_learned_sample_freq.pkl")
    plot()

