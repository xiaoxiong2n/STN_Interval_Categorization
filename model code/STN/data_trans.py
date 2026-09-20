from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio


DATA_DIR = Path("data")


def export_pseudo_population_params() -> None:
    """导出每个 session、每类 pseudo neuron 的 7 个拟合参数。"""
    results = pd.read_pickle(DATA_DIR / "pseudo_population_params.pkl")

    cell_array = np.empty((len(results), len(results[0])), dtype=object)
    for session_idx, session_result in enumerate(results):
        for neuron_idx, neuron_result in enumerate(session_result):
            cell_array[session_idx, neuron_idx] = np.asarray(neuron_result["best_individuals"][0], dtype=float)

    sio.savemat(DATA_DIR / "pseudo_population_params.mat", {"params": cell_array})


def export_global_sample_freq(path: Path, output_path: Path, sample_shape: tuple[int, ...]) -> None:
    """导出 global sample frequency；输入文件顶层包含 best_individual。"""
    result = pd.read_pickle(path)
    params = list(result["best_individual"])
    sample_count = int(np.prod(sample_shape))
    sample_freq = np.asarray(params[:sample_count], dtype=float).reshape(sample_shape)
    scale_slow = float(params[-2])
    scale_fast = float(params[-1])
    sio.savemat(output_path, {"sample_freq": sample_freq, "scale_slow": scale_slow, "scale_fast": scale_fast})


def export_per_session_sample_freq(path: Path, output_path: Path, sample_shape: tuple[int, ...]) -> None:
    """导出 per-session sample frequency；每个 session 保存一套独立 best_individual。"""
    result = pd.read_pickle(path)
    session_results = result["session_results"]
    sample_count = int(np.prod(sample_shape))

    selected_sessions = np.asarray([int(item["session_idx"]) for item in session_results], dtype=int)
    sample_freq = np.empty((len(session_results), *sample_shape), dtype=float)
    scale_slow = np.empty(len(session_results), dtype=float)
    scale_fast = np.empty(len(session_results), dtype=float)

    for row_idx, item in enumerate(session_results):
        params = list(item["best_individual"])
        sample_freq[row_idx] = np.asarray(params[:sample_count], dtype=float).reshape(sample_shape)
        scale_slow[row_idx] = float(params[-2])
        scale_fast[row_idx] = float(params[-1])

    sio.savemat(
        output_path,
        {
            "sample_freq": sample_freq,
            "scale_slow": scale_slow,
            "scale_fast": scale_fast,
            "selected_sessions": selected_sessions,
        },
    )


def export_prediction(path: Path, output_path: Path) -> None:
    """导出 prediction 结果；保持 pickle 中的嵌套结果结构。"""
    results = pd.read_pickle(path)
    sio.savemat(output_path, {"results": results})


def trans_para() -> None:
    """把当前主流程生成的 pickle 结果导出为 MATLAB 可读取的 .mat 文件。"""
    export_pseudo_population_params()

    export_global_sample_freq(
        path=DATA_DIR / "sample_freq.pkl",
        output_path=DATA_DIR / "sample_freq.mat",
        sample_shape=(8, 9),
    )
    export_global_sample_freq(
        path=DATA_DIR / "sample_freq_9.pkl",
        output_path=DATA_DIR / "sample_freq_9.mat",
        sample_shape=(9,),
    )
    export_per_session_sample_freq(
        path=DATA_DIR / "sample_freq_per_session.pkl",
        output_path=DATA_DIR / "sample_freq_per_session.mat",
        sample_shape=(8, 9),
    )
    export_per_session_sample_freq(
        path=DATA_DIR / "sample_freq_9_per_session.pkl",
        output_path=DATA_DIR / "sample_freq_9_per_session.mat",
        sample_shape=(9,),
    )

    export_prediction(
        path=DATA_DIR / "pseudo_population_prediction_pace_rate.pkl",
        output_path=DATA_DIR / "pseudo_population_prediction_pace_rate.mat",
    )
    export_prediction(
        path=DATA_DIR / "pseudo_population_prediction_pace_rate_9.pkl",
        output_path=DATA_DIR / "pseudo_population_prediction_pace_rate_9.mat",
    )
    export_prediction(
        path=DATA_DIR / "pseudo_population_prediction_pace_rate_per_session.pkl",
        output_path=DATA_DIR / "pseudo_population_prediction_pace_rate_per_session.mat",
    )
    export_prediction(
        path=DATA_DIR / "pseudo_population_prediction_pace_rate_9_per_session.pkl",
        output_path=DATA_DIR / "pseudo_population_prediction_pace_rate_9_per_session.mat",
    )


if __name__ == "__main__":
    trans_para()
