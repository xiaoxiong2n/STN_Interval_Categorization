import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import loadmat
import numpy as np
from numba import jit
from scipy.optimize import curve_fit


def read_data():
    path = "../PhotometryDataForModelling/STN_PhotometryAll_PSTH_Sum.mat"
    data = loadmat(path)
    times = data["time"].reshape(-1)
    CueInterval_type = data["CueInterval_type"].reshape(-1)
    PSTH_Sum = [list(session) for session in list(data["PSTH_Sum"])]
    return times, CueInterval_type, PSTH_Sum


def plot_da_curver_combine(ts, intervals, predicted_correct, predicted_error, psth_correct_all, psth_error_all,save_path):
    fig = plt.figure(figsize=(10, 4), dpi=100)
    datas = [[predicted_correct, psth_correct_all], [predicted_error, psth_error_all]]
    temp = np.concatenate([datas], axis=0)
    MAX, MIN = np.max(temp), np.min(temp)
    
    for data_idx, data in enumerate(datas):
        data1=data[0]
        data2 = data[1]
        ax = plt.subplot(1, 2, data_idx + 1)

        for i in range(len(predicted_correct)):
            if i < 4:
                alpha = 1 - (i % 4) / 4
            else:
                alpha = ((i % 4) + 1) / 4
            if i < 4:
                plt.plot(ts, data1[i], color="blue", alpha=alpha)
            else:
                plt.plot(ts, data1[i], color="red", alpha=alpha)
            plt.ylim(MIN - 0.1, MAX + 0.1)
        plt.legend(intervals)
        for i in range(len(predicted_correct)):
            plt.plot(ts, data2[i], color="gray")
            plt.ylim(MIN - 0.1, MAX + 0.1)
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    
def plot_da_curver(ts,intervals,predicted_correct,predicted_error,psth_correct_all,psth_error_all,save_path):
    
   
    fig=plt.figure(figsize=(10,8),dpi=100)
    datas=[predicted_correct,psth_correct_all,predicted_error,psth_error_all]
    temp = np.concatenate([datas],axis=0)
    MAX,MIN=np.max(temp),np.min(temp)
    for data_idx,data in enumerate(datas):
        ax=plt.subplot(2,2,data_idx+1)
        
        for i in range(len(predicted_correct)):
            if i < 4:
                alpha = 1 - (i % 4) / 4
            else:
                alpha = ((i % 4) + 1) / 4
            if i < 4:
                plt.plot(ts, data[i], color="blue", alpha=alpha)
            else:
                plt.plot(ts, data[i], color="red", alpha=alpha)
            plt.ylim(MIN-0.1,MAX+0.1)
        plt.legend(intervals)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()