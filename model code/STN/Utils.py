import matplotlib.pyplot as plt
from scipy.io import loadmat
import numpy as np
from numba import jit
from scipy.optimize import curve_fit


def read_data():
    path = "./PhotometryDataForModelling/STN_PhotometryAll_PSTH_Sum.mat"
    data = loadmat(path)
    times = data["time"].reshape(-1)
    CueInterval_type = data["CueInterval_type"].reshape(-1)
    PSTH_Sum = [list(session) for session in list(data["PSTH_Sum"])]
    return times, CueInterval_type, PSTH_Sum


@jit(nopython=True)
def get_temporal_kernel(evt_t, bin_shift=0):
    # cue_spline = loadmat("../ModellingCode/cue_spline.mat")["cue_spline"].reshape(-1)
    cue_spline = np.array(
        [0.0, 0.026131999, 0.094906174, 0.191889786, 0.302650102, 0.412754384, 0.507769896, 0.573263903, 0.596464253,
         0.579052032, 0.530150204, 0.458943239, 0.374615605, 0.286351771, 0.203336203, 0.13450736, 0.083145407,
         0.046872224, 0.023063676, 0.009095631, 0.002343953, 0.000184509, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    # 卷积
    w = np.convolve(evt_t, cue_spline)
    cue_conv = w[bin_shift: len(evt_t) + bin_shift]
    return cue_conv


from numba import jit


# @jit(nopython=True)
def simulate_single_trial(times, interval, f_tick, A_cue, FR_action_peak, lambda_action,
                          sigma_noise,
                          FR_baseline,
                          T_threshold,with_noise=True):
    T_cue = 0 + interval
    idx_T_cue1 = np.searchsorted(times, 0)
    idx_T_cue2 = np.searchsorted(times, T_cue)

    A_t = np.zeros(len(times))
    A_t[idx_T_cue1:idx_T_cue2 + 1] = f_tick
    # A_t[idx_T_cue2 + 1:] = -f_tick * 0.02
    A_t = np.cumsum(A_t)

    evt = np.zeros(len(times))
    evt[idx_T_cue1] = 1
    evt[idx_T_cue2] = 1
    K_cue = get_temporal_kernel(evt)
    FR_cue = A_cue * K_cue

    FR_total = FR_baseline + A_t + FR_cue

    delta_T_action = np.random.uniform(0.4, 0.7)  # Uniform random delay
    # delta_T_action = 0.55
    T_action = T_cue + delta_T_action

    FR_action = np.zeros(len(times))
    idx_T_action = np.searchsorted(times, T_action)
    FR_action[idx_T_cue2:idx_T_action + 1] = ((FR_action_peak - FR_total[idx_T_cue2]) / (T_action - T_cue)) * (
            times[idx_T_cue2:idx_T_action + 1] - T_cue)

    FR_action[idx_T_action:] = FR_action_peak * np.exp(-lambda_action * (times[idx_T_action:] - T_action))

    # plt.plot(FR_action)
    # plt.show()
    if with_noise:
        # noise = np.random.normal(0, sigma_noise, size=len(times))
        noise_floor = 0.2  # strength of scalar increase
        elapsed_time = np.maximum(times, 0)   # starts growing after cue onset at t=0
        noise_sd = sigma_noise * (noise_floor +  elapsed_time)
        noise= np.zeros(len(times))
        for i in range(len(times)):
            #noise = np.random.normal(0, noise_sd, size=len(times))
            noise[i] = np.random.normal(0,noise_sd[i])
    else:
        noise=np.zeros(len(times))

    # A_t[idx_T_action + 1:] = 0
    FR_total[idx_T_action:] = 0
    # FR_total_with_out_noise = FR_total + FR_action
    FR_total = FR_total + FR_action + noise

    if FR_total[idx_T_cue2] > T_threshold:
        choice = 1
    else:
        choice = 0
    outcome = (choice == 1 and interval > 1.5) or (choice == 0 and interval < 1.5)
    return FR_total, choice, outcome


def fit_4para_logis_fun(TimeInterval, Performance_Long):
    """
    拟合四参数心理物理 logistic 曲线
    输入:
        TimeInterval: 1D array-like, 自变量
        Performance_Long: 1D array-like, 因变量
    输出:
        StimRange: 拟合区间 (100 个点)
        FitCurve: 对应 StimRange 的预测曲线
        popt: 拟合的参数 [u, l, b, s]
        pcov: 协方差矩阵 (可用于估计置信区间)
    """

    # 确保输入是一维数组
    TimeInterval = np.asarray(TimeInterval).ravel()
    Performance_Long = np.asarray(Performance_Long).ravel()

    # 四参数 logistic 模型
    def model_fun(x, u, l, b, s):
        return (u - l) * (np.exp((x - b) / s) / (1 + np.exp((x - b) / s))) + l

    # 设置边界和初始值
    upper_bounds = [np.inf, np.inf, np.max(TimeInterval), 100]
    lower_bounds = [-np.inf, -np.inf, np.min(TimeInterval), 1e-6]
    start_point = [np.min(Performance_Long),
                   np.max(Performance_Long) - np.min(Performance_Long),
                   np.mean(TimeInterval),
                   1]

    # 拟合过程 + 容错机制
    popt, pcov = None, None
    failure_flag = False
    try:
        popt, pcov = curve_fit(model_fun,
                               TimeInterval,
                               Performance_Long,
                               p0=start_point,
                               bounds=(lower_bounds, upper_bounds),
                               maxfev=10000)
    except:
        # 如果第一次拟合失败，收紧上下限再试一次
        upper_bounds = [2, 2, np.max(TimeInterval), 100]
        lower_bounds = [-2, -2, np.min(TimeInterval), 1e-6]
        try:
            popt, pcov = curve_fit(model_fun,
                                   TimeInterval,
                                   Performance_Long,
                                   p0=start_point,
                                   bounds=(lower_bounds, upper_bounds),
                                   maxfev=10000)
        except:
            failure_flag = True
            print("Could not be fitted!")

    # 生成平滑拟合曲线
    StimRange = np.linspace(np.min(TimeInterval) - 0.3,
                            np.max(TimeInterval) + 0.3,
                            100)

    StimRange = np.linspace(0,3,100)

    if not failure_flag:
        FitCurve = model_fun(StimRange, *popt)
    else:
        FitCurve = np.full_like(StimRange, np.nan)
        popt, pcov = None, None

    return StimRange, FitCurve, popt, pcov
