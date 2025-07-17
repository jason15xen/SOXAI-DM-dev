import numpy as np
import math
from datetime import timedelta
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
import pandas as pd
import datetime

from .util.preprocess_to_5min import process_each_feature, process_time_to_5min_interpolate
from .util.sleep_v00_00_01_20250403 import sleep_stage_whole_night

def get_invalid_threshold_by_dc(dc, sleep_f, effort):
    if sum(dc) == 0:
        return 0
    data_array = np.array(dc)
    # 去除为0的值，仅使用非零数据做计算
    non_zero_data = data_array[data_array != 0]
    # 计算平均值和标准差
    mean = np.mean(non_zero_data)
    std = np.std(non_zero_data)
    std_rev = max(std, 10000)
    # 计算异常值的范围
    upper_bound = mean + effort * std_rev

    print("upper_bound: ", upper_bound, "mean: ", mean, "std: ", std)

    return upper_bound

class SleepModel(BaseEstimator, RegressorMixin):
    def __init__(self, sleep_latency, n_class=4, classify_features=['hrv_mean', 'hr_mean'],
                 cluster_interval=3,
                 minimum_sleep_time=15):
        self.sleep_latency = sleep_latency
        self.n_class = n_class
        self.classify_features = classify_features
        self.cluster_interval = cluster_interval
        self.minimum_sleep_time = minimum_sleep_time
        self.daily_out = None
        self.detail_out = None
    def fit(self, features_input_dict, y=None):
        from .common import linear_score_model, inplace_dict_keys, take_nonzero_mean, take_nonzero_nanmean_float, take_nanmax, take_nonzero_min
        # features is a 2D array, get each features according to the key index, using dictionary should be better

        ## processing the data, interpolate the missing data
        features_input_dict = process_time_to_5min_interpolate(features_input_dict)

        time_feature = features_input_dict['time']
        sleep_time_features = features_input_dict['sleep']  # storing how much time user in stable state in each 5 minutes
        sleep_stage_features_out = [-1] * len(time_feature)  # for output the sleep prediction
        HR_features = features_input_dict['hr_mean']
        HRv_features = features_input_dict['hrv_mean']
        AHI_features = features_input_dict['ahi']
        respirate_features = features_input_dict['respirate_rate']
        temperature_features = features_input_dict['T']
        valid = features_input_dict['valid']
        ZC_features = features_input_dict['actigraph']
        dc = features_input_dict['dc']

        # get the invalid threshold
        invalid_threshold = get_invalid_threshold_by_dc(dc, sleep_time_features, 1)

        sample_interval = 5

        # get the length of the features
        num_one_feature = len(time_feature)
        sleep_trip_index = []  # store the sleep trip information
        sleep_features = []  # store the features that input to Classification model, only the samples in the sleep trip is input to the model
        sleep_index = []  # store the index of the sample that input to Classification model,  only the samples in the sleep trip is input to the model

        sleep_start_index_buffer = [] #store the index of samples that during the latency time
        sleep_start = False  # current sample, whether the sleep trip starts or not
        sleep_start_last = False  # is last sample is in a sleep trip, used to check whether it is time to end a sleep trip

        sleep_duration_count = 0  # get the accumulated sleep duration, this will trigger the start of a sleep trip. It will increase with current sleep time and decrease with current awake time. Limit its range to 0~self.sleep_latency
        time_last_sample = time_feature[0]

        # Go through all the samples if there are more than 2 samples
        if num_one_feature > 1:
            for k in range(1, num_one_feature):
                # if current sample is not wearing or in charging
                # if not valid[k]: # or temperature_features[k] < 28:
                if (not valid[k]) or (temperature_features[k] < 27) or (dc[k] > invalid_threshold):
                    # set the sleep time of this sample to be 0
                    sleep_time_features[k] = 0
                    # set the value for output to be -1, means awake, so it will not be counted as sleep
                    sleep_stage_features_out[k] = -1

                time_current_sample = time_feature[k]
                duration_current_sleep = sleep_time_features[k]  # current sample, get the sleep time
                duration_current_awake = sample_interval - sleep_time_features[k]  # current sample, get the sleep time

                sleep_duration_add = duration_current_sleep - 2 * duration_current_awake

                if sleep_duration_count + sleep_duration_add <= 0:
                    sleep_duration_count = 0
                    sleep_start_index_buffer = []
                elif sleep_duration_count + sleep_duration_add >= self.sleep_latency:
                    if sleep_duration_count < self.sleep_latency:
                        sleep_start_index_buffer.append(k)
                    sleep_duration_count = self.sleep_latency
                else:
                    if sleep_duration_add > 0:
                        sleep_start_index_buffer.append(k)
                    sleep_duration_count = sleep_duration_count + sleep_duration_add

                if sleep_duration_count == self.sleep_latency:
                    sleep_start = True
                if sleep_duration_count < self.sleep_latency or (
                        time_current_sample - time_last_sample).total_seconds() / 60 > 30:
                    sleep_start = False

                # store the current sleep time as sleep_last, for comparing with next sample
                time_last_sample = time_current_sample

                if sleep_start:
                    # if it is changing from wake to sleep state, then add all the converting data in latency period to the prediction input
                    if not sleep_start_last:
                        for index_in_start_buffer in sleep_start_index_buffer:
                            sleep_features.append([features_input_dict[m][index_in_start_buffer] for m in self.classify_features])
                            sleep_index.append(index_in_start_buffer)
                        sleep_start_index_buffer = []
                    # if it is already during sleep, directly add current sample
                    else:
                        sleep_features.append([features_input_dict[m][k] for m in self.classify_features])
                        sleep_index.append(k)
                else:
                    sleep_stage_features_out[k] = -1
                    # sleep_time_features[k] = 0

                if (not sleep_start) and sleep_start_last:  # if it is changing from sleep to awake
                    if (time_feature[sleep_index[-1]] - time_feature[sleep_index[0]]).total_seconds() / 60 >= self.minimum_sleep_time:
                        sleep_trip_index.append([sleep_index[0], sleep_index[-1], sleep_index, sleep_features])

                        # temporarily memo the sleep/awake label
                        stages_classified = [10] * len(sleep_features)
                        for n in range(len(stages_classified)):
                            # sleep_time_features[sleep_index[n]] = stages_classified[n]
                            sleep_stage_features_out[sleep_index[n]] = stages_classified[n]  # save the analysis results

                    sleep_features = []
                    sleep_index = []

                sleep_start_last = sleep_start

        if len(sleep_index) >= 2:
            if (time_feature[sleep_index[-1]] - time_feature[sleep_index[0]]).total_seconds() / 60 >= self.minimum_sleep_time:
                sleep_trip_index.append([sleep_index[0], sleep_index[-1], sleep_index, sleep_features])

                # temporarily memo the sleep/awake label
                stages_classified = [10] * len(sleep_features)
                for n in range(len(stages_classified)):
                    sleep_stage_features_out[sleep_index[n]] = stages_classified[n]

        if len(sleep_trip_index) > 0:

            sleep_cluster = []
            current_cluster = [0, 0, 0]

            # Get the cluster information
            for i, k in enumerate(sleep_trip_index):
                # For analyzing the first sleep trip
                if current_cluster[0] == 0:
                    current_cluster = k.copy()
                else:
                    if math.floor((time_feature[k[0]] - time_feature[current_cluster[
                        1]]).total_seconds() / 60) < 60 * self.cluster_interval:  # successive interval less than 2 hours
                        current_cluster[1] = k[1]
                        current_cluster[2] += k[2]
                        current_cluster[3] += k[3]
                    else:
                        sleep_cluster.append(current_cluster.copy())
                        # reset the temporary buffer to current sleep trip
                        current_cluster = k.copy()
            if current_cluster[0] > 0:
                sleep_cluster.append(current_cluster.copy())
            sleep_cluster_sorted = sorted(sleep_cluster, key=lambda x: x[1] - x[0], reverse=True)
            # Finished clustering

            # 1.  Only output the longest sleep
            sleep_out_trip = sleep_cluster_sorted[0]

            # Todo: give the sleep stage information here
            stage_input_features = [[HRv_features[i], HR_features[i]] for i in range(sleep_out_trip[0], sleep_out_trip[1] + 1)]
            whole_night_stages = sleep_stage_whole_night(stage_input_features, sleep_stage_features_out[sleep_out_trip[0]: sleep_out_trip[1] + 1]).fit()
            sleep_stage_features_out[sleep_out_trip[0]: sleep_out_trip[1] + 1] = whole_night_stages

            # Set the awake according to the sleep time in each 5 minutes, set it as awake if awake is larger than 1 minute
            for i in range(sleep_out_trip[0], sleep_out_trip[1] + 1):
                if sleep_time_features[i] <5:
                    sleep_stage_features_out[i] = -1  # awake

            # if the longest sleep time is less than 6*5=30min minutes, then it is classified as nap, only output the nap time, not output sleep
            if len(sleep_out_trip[2]) <= 6:
                self.detail_out = {
                    "time": [],
                    "hr_mean": [],
                    "hrv_mean": [],
                    "respiration": [],
                    "ahi": [],
                    "sleep": [],
                }
                self.daily_out = {
                    "start_time": None,
                    "end_time": None,
                    "total_sleep_time": 0,
                    "REM_time": 0,
                    "n1_time": 0,
                    "n2_time": 0,
                    "n3_time": 0,
                    "sleep_score": 0,
                    "efficiency": 0,
                    "nap_time": sum(
                        [sleep_time_features[kk] for kk in sleep_out_trip[2]]
                    ),
                    "hr_mean": 0,
                    "hr_min": 0,
                    "hrv_mean": 0,
                    "respiration_rate": 0,
                    "ahi_max": 0,
                    "sleep_latency": 0,
                }
                if -1 in AHI_features:
                    self.daily_out["ahi_max"] = -1
                return self
            else:

                latency_zc_th = 400
                latency_max_count = 12
                try:
                    # if False:
                    # if user sync the data after awaking for a while (at least 5 minutes):
                    first_index = sleep_out_trip[0]-1
                    if sleep_out_trip[1] + 2 < len(time_feature) and (pd.Timestamp(time_feature[sleep_out_trip[1] + 1]) - pd.Timestamp(time_feature[sleep_out_trip[1] ])).total_seconds()<=300:
                        time_feature_output = time_feature[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        sleep_time_features_output = sleep_time_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        HR_features_output = HR_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        HRv_features_output = HRv_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        AHI_features_output = AHI_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        respirate_features_output = respirate_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 2]
                        sleep_stage_features_output = [-1] * 1 + sleep_stage_features_out[
                                                                sleep_out_trip[0]:sleep_out_trip[1]+1] + [
                                                        -1]
                    else:
                        time_feature_output = time_feature[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [pd.Timedelta(minutes=5)+time_feature[sleep_out_trip[1]]]
                        sleep_time_features_output = sleep_time_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [0]
                        HR_features_output = HR_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [HR_features[sleep_out_trip[1]]]
                        HRv_features_output = HRv_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [HRv_features[sleep_out_trip[1]]]
                        AHI_features_output = AHI_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [AHI_features[sleep_out_trip[1]]]
                        respirate_features_output = respirate_features[sleep_out_trip[0] - 1:sleep_out_trip[1] + 1] + [respirate_features[sleep_out_trip[1]]]
                        sleep_stage_features_output = [-1] * 1 + sleep_stage_features_out[
                                                                 sleep_out_trip[0]:sleep_out_trip[1] + 1] + [
                                                          -1]

                    latency_count = 0
                    latency_index = sleep_out_trip[0] - 1
                    latency = 5 - sleep_time_features[latency_index]
                    while latency_count < latency_max_count and latency_index > 0 and latency_index-1 > 0:
                        if ((ZC_features[latency_index] < latency_zc_th or ZC_features[latency_index - 1] < latency_zc_th)
                                and ((valid[latency_index] > 0) and (temperature_features[latency_index] >= 27))):
                            latency += 5
                            latency_count += 1
                            latency_index -= 1
                        else:
                            break

                except:
                    # else:
                    # if user sync data immediately after awaking (The least sleep_f is 5):
                    first_index = sleep_out_trip[0]
                    time_feature_output = time_feature[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [pd.Timedelta(minutes=5)+time_feature[sleep_out_trip[1]]]
                    sleep_time_features_output = sleep_time_features[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [0]
                    HR_features_output = HR_features[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [HR_features[sleep_out_trip[1]]]
                    HRv_features_output = HRv_features[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [HRv_features[sleep_out_trip[1]]]
                    respirate_features_output = respirate_features[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [respirate_features[sleep_out_trip[1]]]
                    AHI_features_output = AHI_features[sleep_out_trip[0]:sleep_out_trip[1] + 1] + [AHI_features[sleep_out_trip[1]]]
                    sleep_stage_features_output = sleep_stage_features_out[sleep_out_trip[0]:sleep_out_trip[1]+1] + [-1]
                    latency_count = 0
                    latency_index = sleep_out_trip[0]
                    latency = 5 - sleep_time_features[latency_index]
                    while latency_count < latency_max_count and latency_index > 0 and latency_index - 1 > 0:
                        if ((ZC_features[latency_index] < latency_zc_th or ZC_features[latency_index - 1] < latency_zc_th)
                                and ((valid[latency_index] > 0) and (temperature_features[latency_index] >= 27))):
                            latency += 5
                            latency_count += 1
                            latency_index -= 1
                        else:
                            break

                time_feature_output = time_feature[latency_index: first_index] + time_feature_output
                sleep_time_features_output = sleep_time_features[latency_index: first_index] + sleep_time_features_output
                HR_features_output = HR_features[latency_index: first_index] + HR_features_output
                HRv_features_output = HRv_features[latency_index: first_index] + HRv_features_output
                respirate_features_output = respirate_features[latency_index: first_index] + respirate_features_output
                AHI_features_output = AHI_features[latency_index: first_index] + AHI_features_output
                sleep_stage_features_output = sleep_stage_features_out[latency_index: first_index] + sleep_stage_features_output

                try:
                    start_time_trip = time_feature[sleep_out_trip[0]] - timedelta(minutes=sleep_time_features[sleep_out_trip[0] - 2])
                except:
                    start_time_trip = time_feature[sleep_out_trip[0]]

                try:
                    end_time_trip = time_feature[sleep_out_trip[1]] - timedelta(minutes=5- sleep_time_features[sleep_out_trip[1] ])
                except:
                    end_time_trip = time_feature[sleep_out_trip[1]]



                # 2.  Get the nap information if there is nap
                nap_total_time = 0
                if len(sleep_cluster_sorted) > 1:
                    nap_trip = sleep_cluster_sorted[1]
                    try:
                        nap_start_time_trip = time_feature[nap_trip[0]] - timedelta(minutes=sleep_time_features[nap_trip[0] - 2])
                    except:
                        nap_start_time_trip = time_feature[nap_trip[0]]

                    try:
                        nap_end_time_trip = time_feature[nap_trip[1]] - timedelta(minutes=5-sleep_time_features[nap_trip[1]])
                    except:
                        nap_end_time_trip = time_feature[nap_trip[1]]
                    nap_total_time = round((nap_end_time_trip - nap_start_time_trip).total_seconds() / 60)

            self.detail_out = {
                "time": time_feature_output,
                "hr_mean": HR_features_output,
                "hrv_mean": HRv_features_output,
                "respiration": respirate_features_output,
                "ahi": AHI_features_output,
                "sleep": sleep_stage_features_output,
                "sleep_time": sleep_time_features_output
            }
            print(f"sleep_time_features:len= {len(sleep_time_features)}, ")

            if -1 in AHI_features_output:
                # contain invalid AHI (switch off) data during sleep
                ahi = -1
            else:
                total_sleep_time = round((end_time_trip - start_time_trip).total_seconds() / 60)
                ahi_ratio = sum(AHI_features_output) * 10 / (total_sleep_time * 60)
                ahi = ratio_ahi_converter(ahi_ratio)
            self.daily_out = {
                "start_time": None,
                "end_time": None,
                "total_sleep_time": 0,
                "REM_time": 0,
                "n1_time": 0,
                "n2_time": 0,
                "n3_time": 0,
                "sleep_score": 0,
                "efficiency": 0,
                "sleep_score": 0,
                "nap_time": nap_total_time,
                "hr_mean": take_nonzero_mean(HR_features_output),
                "hr_min": take_nonzero_min(HR_features_output),
                "hrv_mean": take_nonzero_mean(HRv_features_output),
                "respiration_rate": take_nonzero_nanmean_float(respirate_features_output),
                "ahi_max": ahi,
                "sleep_latency": latency,
            }
        else:
            self.detail_out = {
                "time": [],
                "hr_mean": [],
                "hrv_mean": [],
                "respiration": [],
                "ahi": [],
                "sleep": [],
            }
            self.daily_out = {
                "start_time": None,
                "end_time": None,
                "total_sleep_time": 0,
                "REM_time": 0,
                "n1_time": 0,
                "n2_time": 0,
                "n3_time": 0,
                "sleep_score": 0,
                "efficiency": 0,
                "nap_time": 0,
                "hr_mean": 0,
                "hr_min": 0,
                "hrv_mean": 0,
                "respiration_rate": 0,
                "ahi_max": 0,
                "sleep_latency": 0,
            }
        return self

    def transform(self, features_input_dict, y=None):
        return {
            "detail_out": self.detail_out,
            "daily_out": self.daily_out
        }

# detail_out["sleep"] time interval 5min → 1min.
class SleepTimeIntervalConverter(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.daily_out = None
        self.detail_out = None

    def fit(self, sleep_dict,  y=None):
        from .common import linear_score_model
        sleep_detail_out, sleep_daily_out = sleep_dict["detail_out"], sleep_dict["daily_out"]
        if len(sleep_detail_out["time"]) == 0:
            self.detail_out = sleep_detail_out
            self.detail_out['sleep_1min'] = []
            self.daily_out = sleep_daily_out
            self.daily_out["awake_time"] = 0
            self.daily_out["sleep_total_time_exclude_awake"] = 0
            self.daily_out["light_time"] = 0
            self.daily_out["deep_time"] = 0
            return self
        sleep_new = []
        for i in range(len(sleep_detail_out["time"])):
            if sleep_detail_out["sleep_time"][i] == 0:
                sleep_new.append([-1]*5)
            elif sleep_detail_out["sleep_time"][i] == 5:
                sleep_new.append([sleep_detail_out["sleep"][i]]*5)
            elif sleep_detail_out["sleep"][i] == -1:
                add_sleep = []
                if i == 0:
                    # if index = 0, compensate by -1.
                    for j in range(sleep_detail_out["sleep_time"][i]):
                        add_sleep.append(-1)
                else:
                    # compensate by 1 before sleep stage.
                    for j in range(sleep_detail_out["sleep_time"][i]):
                        add_sleep.append(sleep_detail_out["sleep"][i - 1])
                for j in range(5 - sleep_detail_out["sleep_time"][i]):
                    add_sleep.append(sleep_detail_out["sleep"][i])
                sleep_new.append(add_sleep)
            else:
                add_sleep = []
                if i == 0:
                    # if index = 0, compensate by -1.
                    for j in range(5-sleep_detail_out["sleep_time"][i]):
                        add_sleep.append(-1)
                else:
                    # compensate by 1 before sleep stage.
                    for j in range(5-sleep_detail_out["sleep_time"][i]):
                        add_sleep.append(sleep_detail_out["sleep"][i-1])
                for j in range(sleep_detail_out["sleep_time"][i]):
                    add_sleep.append(sleep_detail_out["sleep"][i])
                sleep_new.append(add_sleep)
        start_time = pd.Timestamp(sleep_daily_out['start_time'])
        end_time = pd.Timestamp(sleep_daily_out['end_time'])
        # sleep_new  = fix_sleep_by_start_or_end_time(True, sleep_detail_out['time'][0], start_time, sleep_new)
        # sleep_new  = fix_sleep_by_start_or_end_time(False, sleep_detail_out['time'][-1]+datetime.timedelta(minutes=6), end_time, sleep_new)

        detail_out_1min, daily_out_1min = get_sleep_info_from_one_min_interval_data(sleep_new, sleep_detail_out["time"], sleep_daily_out['sleep_latency'])
        sleep_new_ = []
        for i in range(int(len(detail_out_1min["sleep"])/5)):
            add_sleep = detail_out_1min["sleep"][5*i:5*i+5]
            sleep_new_.append(add_sleep)

        self.detail_out = {
            "time": sleep_detail_out["time"],
            "hr_mean": sleep_detail_out["hr_mean"],
            "hrv_mean": sleep_detail_out["hrv_mean"],
            "respiration": sleep_detail_out["respiration"],
            "ahi": sleep_detail_out["ahi"],
            "sleep": sleep_detail_out["sleep"],
            "sleep_1min": sleep_new_,
        }
        # replace daily_info by new detail_sleep.
        self.daily_out = sleep_daily_out
        self.daily_out["start_time"] = daily_out_1min["start_time"]
        self.daily_out["end_time"] = daily_out_1min["end_time"]
        self.daily_out["total_sleep_time"] = daily_out_1min["total_sleep_time"]
        self.daily_out["sleep_total_time_exclude_awake"] = daily_out_1min["total_sleep_time"] - daily_out_1min["awake_time"]
        self.daily_out["awake_time"] = daily_out_1min["awake_time"]
        self.daily_out["REM_time"] = daily_out_1min["REM_time"]
        self.daily_out["n1_time"] = daily_out_1min["n1_time"]
        self.daily_out["n2_time"] = daily_out_1min["n2_time"]
        self.daily_out["n3_time"] = daily_out_1min["n3_time"]
        self.daily_out["light_time"] = daily_out_1min["n1_time"] + daily_out_1min["n2_time"]
        self.daily_out["deep_time"] = daily_out_1min["n3_time"]
        self.daily_out["efficiency"] = daily_out_1min["efficiency"]
        self.daily_out["sleep_score"] = daily_out_1min["sleep_score"]
        return self
    
    def transform(self, sleep_dict, y=None):
        return self.detail_out, self.daily_out


def choronotype_process(sleep_info_df):
    is_valid_sleep_data, sleep_info_df = extract_valid_sleep_total_time(sleep_info_df)
    if not is_valid_sleep_data:
        return None
    chronotype = classify_chronotype(sleep_info_df["sleep_start_time_offset_mins"].to_list())
    return chronotype

# determine whether sleep data is valid or not and delete invalid sleep start time.
def extract_valid_sleep_total_time(sleep_info_df):
    count = 0
    for index, row in sleep_info_df.iterrows():
        if row["sleep_total_time"] >= 180:
            count += 1
        else:
            sleep_info_df["sleep_start_time_offset_mins"][index] = np.nan
    if count >= 30:
        return True, sleep_info_df
    else:
        return False, sleep_info_df


def classify_chronotype(sleep_start_time_list):
    sigma_start_time = np.nanstd(sleep_start_time_list)
    median_start_time = np.nanmedian(sleep_start_time_list)
    # threshold determined by past data.
    if sigma_start_time > 240:
        return 'irregular'
    compare_time_base = -300 #datetime.time(19, 0, 0)
    compare_time_1 = -180 #datetime.time(21, 0, 0)
    compare_time_2 = -60 #datetime.time(23, 0, 0)
    compare_time_3 = 0 #datetime.time(0, 0, 0)
    compare_time_4 = 60 #datetime.time(1, 0, 0)
    compare_time_5 = 360 #datetime.time(6, 0, 0)
    if median_start_time >= compare_time_base and median_start_time <= compare_time_1:
        return 'early_morning'
    elif median_start_time > compare_time_1 and median_start_time <= compare_time_2:
        return 'morning'
    elif median_start_time > compare_time_2 and median_start_time <= compare_time_3:
        return 'intermediate'
    elif median_start_time > compare_time_3 and median_start_time <= compare_time_4:
        return 'night'
    elif median_start_time > compare_time_4 and median_start_time <= compare_time_5:
        return 'late_night'
    else:
        return "day_night_reverse"


def ratio_ahi_converter(ratio):
    if ratio < 0.010575:
        min_ratio = 0
        max_ratio = 0.010575
        min_ahi = 0
        max_ahi = 5
    elif ratio < 0.0198730:
        min_ratio = 0.010575
        max_ratio = 0.0198730
        min_ahi = 5
        max_ahi = 15
    elif ratio < 0.045527:
        min_ratio = 0.0198730
        max_ratio = 0.045527
        min_ahi = 15
        max_ahi = 30
    else:
        min_ratio = 0.045527
        max_ratio = 1
        min_ahi = 30
        max_ahi = 100
    ahi = (max_ahi - min_ahi) * (ratio - min_ratio) / (max_ratio - min_ratio) + min_ahi
    return int(ahi)

# modify sleep_1min by start_time or end_time.
def fix_sleep_by_start_or_end_time(is_start, detail_time_first_or_end, sleep_start_or_end_time, sleep_list):
    count = 0
    current_time = detail_time_first_or_end
    while current_time != sleep_start_or_end_time:
        first_index = count // 5
        second_index = count % 5
        # if sleep_end_time fix, first replacement is skipped because end index starts with [-1][0], not contains [0][0].
        if is_start is True or count != 0:
            sleep_list[first_index][second_index] = np.nan
        if is_start:
            count += 1
            current_time += datetime.timedelta(minutes=1)
        else:
            count -= 1
            current_time -= datetime.timedelta(minutes=1)
    return sleep_list

def get_sleep_info_from_one_min_interval_data(sleep_1min, time_5min, latency, sample_interval=5):
    from .common import linear_score_model
    sleep_1min_1d = [k for sub in sleep_1min for k in sub]
    time_1min_1d = [pd.Timestamp(sub) + pd.Timedelta(minutes=-(4-k)) for sub in time_5min for k in range(sample_interval)]
    num_data_1min = len(sleep_1min_1d)
    start_index_1min, end_index_1min = 0, 0
    # find the start time again
    for i in range(num_data_1min):
        if sleep_1min_1d[i] >= 0:
            start_index_1min = i
            break
        else:
            sleep_1min_1d[i] = -1
    # find the end time again
    for i in range(num_data_1min):
        if sleep_1min_1d[num_data_1min-i-1] >= 0:
            end_index_1min = num_data_1min-i-1
            break
        else:
            sleep_1min_1d[num_data_1min-i-1] = -1

    # find the index of starting and ending of sleep
    start_index_1min_with_latency = start_index_1min - latency if start_index_1min - latency >= 0 else 0
    start_time_1min = time_1min_1d[start_index_1min_with_latency]
    end_time_1min = time_1min_1d[end_index_1min] + pd.Timedelta(minutes=1)
    sleep_total_1min = sleep_1min_1d[start_index_1min_with_latency: end_index_1min+1]

    # Get summary info of the sleep
    total_time_1min = len(sleep_total_1min)
    awake_time = sleep_total_1min.count(-1)
    REM_time = sleep_total_1min.count(0)
    n1_time = sleep_total_1min.count(1)
    n2_time = sleep_total_1min.count(2)
    n3_time = sleep_total_1min.count(3)
    total_time_exclude_awake = total_time_1min - awake_time

    sleep_efficiency_1min = total_time_exclude_awake / total_time_1min
    sleep_s_1min = round(100 * total_time_exclude_awake / total_time_1min) if total_time_1min / 480 > 1 else round(100 * total_time_exclude_awake / 480)

    # Output the sleep information
    detail_out_1min = {
        "time": time_1min_1d,
        "sleep": sleep_1min_1d,
    }

    daily_out_1min = {
        "start_time": start_time_1min,
        "end_time": end_time_1min,
        "total_sleep_time": total_time_1min,
        "awake_time": awake_time,
        "REM_time": REM_time,
        "n1_time": n1_time,
        "n2_time": n2_time,
        "n3_time": n3_time,
        "efficiency": sleep_efficiency_1min,
        "sleep_score": linear_score_model(sleep_s_1min, (0, 0), (100, 100)),
    }

    return detail_out_1min, daily_out_1min
