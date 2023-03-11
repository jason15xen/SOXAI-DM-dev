import math
from datetime import datetime, timedelta, timezone
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.dates as mdates
import numpy as np
from scipy import interpolate


def plot_data(data, title=""):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    pd.options.plotting.backend = "matplotlib"
    pd.DataFrame(data['detail']).plot(style='.-', x='time', subplots=True, figsize=(12, 8), title=title)
    daily_info = data['daily_info']
    str_output = str(daily_info)
    ax = plt.gca()
    print(str_output)
    # # Set format, plot dailyinfo text
    try:
        # ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        xbound = ax.get_xbound()
        ybound = ax.get_ybound()
        y_offset = ybound[0] - (ybound[1] - ybound[0])
        ax.text(xbound[0], y_offset, str_output, size=8)
    except:
        return None
    # print(str_output)
    # plt.show()


def time_filter_feature(features, is_sleep=True, query_day=None):
    # local_time =  pd.Timestamp(features['time'][ -10 ]).date()
    # tzinfo = features['time'][0].tz
    try:
        JST_tzinfo = timezone(timedelta(hours=9))
        time_start = features['time'][0]
        time_end = features['time'][-1]
        if isinstance(time_start, pd.Timestamp):
            tzinfo = time_start.tz if time_start.tz is not None else JST_tzinfo
            if time_start.tz is None:
                feature_starttime = time_start.tz_localize(tzinfo)
                feature_endtime = time_end.tz_localize(tzinfo)
            else:
                feature_starttime = time_start
                feature_endtime = time_end
        else:
            tzinfo = JST_tzinfo
            feature_starttime = pd.Timestamp(features['time'][0], tzinfo=tzinfo)
            feature_endtime = pd.Timestamp(features['time'][-1], tzinfo=tzinfo)

        time_delta = pd.Timestamp(feature_endtime.date(), tzinfo=tzinfo) - pd.Timestamp(feature_starttime.date(),
                                                                                        tzinfo=tzinfo)
        if time_delta >= pd.Timedelta('24h'):
            if query_day is None:
                local_time = pd.Timestamp(feature_endtime.date(), tzinfo=tzinfo)
            else:
                local_time = pd.Timestamp(query_day, tzinfo=tzinfo)
            df = pd.DataFrame(features)
            if is_sleep:
                start_time = local_time + pd.Timedelta('-4h')
                end_time = local_time + pd.Timedelta('20h')
            else:
                start_time = local_time + pd.Timedelta('0h')
                end_time = local_time + pd.Timedelta('23h59min')
            query_str = "time >= \' " + start_time.isoformat() + "\' & time <= \'" + end_time.isoformat() + " \' "
            # print(query_str)
            filter_feature = df.query(query_str).copy().to_dict("list")
            print('model input start_time:', filter_feature['time'][0], 'data end_time:', filter_feature['time'][-1])
            return filter_feature
        else:
            return features
    except:
        return features


def linear_score_model(value, p1=(2000, 10), p2=(10000, 100)):
    """convert a value to score, socre will saturate at p1 and p2, and will be linear between tow points

    Args:
        value (int,float): value which need convert to score
        p1 (tuple, optional): saturate point 1. Defaults to (2000, 10 ).
        p2 (tuple, optional): saturate point 2. Defaults to (10000,100).

    Returns:
        int: score value
    """
    diff_p = (p2[0] - p1[0], p2[1] - p1[1])
    linear_f = lambda x: p1[1] + (diff_p[1]) * ((x - p1[0]) / diff_p[0])
    if value < p1[0]:
        return int(p1[1])
    elif value >= p1[0] and value < p2[0]:
        return int(linear_f(value))
    else:
        return int(p2[1])


# def test_activity_socre():
#     step_arr = np.arange(500,15000,200)
#     plt.plot(step_arr,list(map(activity_socre,step_arr)))
apply_func_on = lambda func, x: list(map(func, np.array(x)))

def cal_activity_score_by_step(steps, target_value=10000):
    lower_threshold = target_value*0.2
    upper_threshold = target_value*2
    if steps is None:
        return 0
    if steps < lower_threshold:
        return linear_score_model(steps, (0, 0), (lower_threshold, 10))
    elif steps >= lower_threshold and steps < target_value:
        return linear_score_model(steps, (lower_threshold, 10), (target_value, 80))
    elif steps >= target_value and steps < upper_threshold:
        return linear_score_model(steps, (target_value, 80), (upper_threshold, 99))
    else:
        return 100
    # return linear_score_model(steps, (2000, 10), (target_value, max_score))

def steps_to_kcal(total_steps, weight=70):
    if total_steps < 0:
        return 0
    weight_x = [45,55,64,73,82,91,100,114,125,136]
    kcal_y =   [0.028,0.032,0.038,0.045,0.049,0.055,0.060,0.068,0.075,0.082]
    interpolate_func = interpolate.interp1d(weight_x, kcal_y, kind='linear', fill_value='extrapolate')
    return round(total_steps * interpolate_func(weight),1)

def activity_model(features, user_info:dict):
    target_step = 10000
    user_weight = 70
    if user_info is not None:
        if 'step_goal' in user_info.keys() and user_info['step_goal'] is not None:
            target_step = int(user_info['step_goal'])
        if 'weight' in user_info.keys() and user_info['weight'] is not None:
            user_weight = int(user_info['weight'])
    target_step = 10000  # fix target step doesn't change with user's setting

    filt_step_by_amount = lambda x: 0 if x < 80 else x
    features['steps'] = list(map(filt_step_by_amount, features['steps']))
    total_steps = np.sum(features['steps'])
    calorie_conv = lambda x: int(steps_to_kcal(x, user_weight) if x > 5 else 0)
    features['calorie'] = list(map(calorie_conv, np.array(features['steps'])))
    total_calories = np.sum(features['calorie'])
    daily_info = {}
    actvity_socore = cal_activity_score_by_step(total_steps, target_step)
    daily_info['activity_score'] = actvity_socore
    daily_info['activity_steps'] = total_steps
    daily_info['activity_calories'] = total_calories
    return filter_valid(features), daily_info


def stress_model(features):
    # These two features are used in calculate stress value
    lfhf_stress_score = lambda x: linear_score_model(10 * x, (10, 0), (80, 95))
    # as metioned in https://www.whoop.com/thelocker/member-averages-recovery-strain-sleep-hrv/
    # when hrv is bigger, age is small
    hrv_stress_score = lambda x: linear_score_model(x if x > 0 else 91, (40, 80), (90, 0))
    stress_score_filter = lambda x: linear_score_model(x, (0, 0), (100, 100))

    #         act = features['actigraph']
    #     stable_filter = lambda x: np.where(np.array(act) < 200, x, 0)
    # during sleep, the stress should have smaller value
    sleep_filter = lambda x, ratio: np.where(np.array(features['sleep']) > 0, x * ratio, x)

    hrv_score = apply_func_on(hrv_stress_score, sleep_filter(np.array(features['hrv_mean']), 1.5))
    features['hrv_stress'] = hrv_score

    #     lf_hf_stable = stable_filter(features['lf_hf'])
    if "lf_hf" in features.keys():
        lf_hf_stable = sleep_filter(np.array(features['lf_hf']), 0.5)
        # lf_hf_stable = features['lf_hf']
        lf_hf_stress = apply_func_on(lfhf_stress_score, lf_hf_stable)
        features['lf_hf'] = lf_hf_stress
        # if lf_hf is amost zero, then stress value doesn't affect by lf_hf, else it will influence stress value
        lower_part = lambda x: linear_score_model( x, (0, 0), (100, 40))
        upper_part = lambda x: linear_score_model( x, (0, 0), (100, 60))
        stress = np.array(apply_func_on(lower_part, lf_hf_stress)) + np.array(apply_func_on(upper_part, hrv_score))
        # stress = np.mean([0.8 * np.array(lf_hf_stress), 1.0 * np.array(hrv_score)], axis=0, dtype=int)
        features['stress'] = stress
        return apply_func_on(stress_score_filter, stress)
    else:
        return hrv_score


def filter_valid(features):
    df = pd.DataFrame(features)
    # fill nan into columns except time column
    df.loc[df['valid'] == 0, df.columns != 'time'] = np.NaN
    return df.to_dict('list')


def health_model(features):
    stress_health_score = lambda x: linear_score_model(x, (15, 100), (70, 0))
    # HR socre, take the min hr from hr series, when hr smaller than 50, hr_score is 100
    hr_score = lambda x: linear_score_model(x, (50, 100), (100, 50))

    # spo2_cal = lambda x: int(100*x) if int(x*100) < 100 else 99
    spo2_cal = lambda x: int(100 - (x - 0.7) / (2 - 0.7) * 15) if int(100 - (x - 0.7) / (2 - 0.7) * 15) < 100 and int(
        100 - (x - 0.7) / (2 - 0.7) * 15) > 85 else 99 if int(100 - (x - 0.7) / (2 - 0.7) * 15) > 100 else 0

    temp_filter = lambda x: x if 30 < x < 50 else 0
    hr_filter = lambda x: x if 40 < x < 150 else 0

    interp_zero = lambda x: pd.Series(x).replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN,
                                                                                                        0).to_list()

    # stress smaller than 15 is 100, stress bigger than 70 score is 15
    take_nonzero_mean = lambda x: 0 if np.all(np.array(x) == 0) else np.mean(np.array(x)[np.nonzero(x)], dtype=int)
    take_nonzero_min = lambda x: 0 if np.all(np.array(x) == 0) else np.min(np.array(x)[np.nonzero(x)])
    take_nonzero_float = lambda x: 0 if np.all(np.array(x) == 0) else np.mean(np.array(x)[np.nonzero(x)], dtype=float)
    stress_arr = stress_model(features)
    stress_mean, stress_max, stress_min = smooth(features['time'], stress_arr, 15)
    features['spo2_100'] = apply_func_on(spo2_cal, features['spo2_mean'])
    features['spo2_100'] = interp_zero(features['spo2_100'])
    features['T'] = apply_func_on(temp_filter, features['T'])
    features['T'] = interp_zero(features['T'])
    features['hr_mean'] = apply_func_on(hr_filter, features['hr_mean'])
    features['hr_mean'] = interp_zero(features['hr_mean'])
    features['hrv_mean'] = interp_zero(features['hrv_mean'])
    features['stress'] = stress_arr
    features['blood_pressure'] = np.random.randint(85, 130, len(features['time']))
    daily_info = {}
    stress_mean = take_nonzero_mean(features['stress'])
    daily_info["health_hr"] = take_nonzero_mean(features['hr_mean'])
    daily_info["health_hrv"] = take_nonzero_mean(features['hrv_mean'])
    daily_info["health_stress"] = stress_mean
    daily_info["health_spo2"] = take_nonzero_mean(features['spo2_100'])
    daily_info["health_temperature"] = take_nonzero_float(features['T'])
    daily_info["health_blood_pressure"] = take_nonzero_mean(features['blood_pressure'])
    # health socre calculated by mean the stress score and hr score
    daily_info["health_score"] = int(np.mean([stress_health_score(stress_mean), hr_score(daily_info["health_hr"])]))

    return filter_valid(features), daily_info


def inplace_dict_keys(input_dict, sel_keys, output_keys):
    for old_key, new_key in zip(sel_keys, output_keys):
        if old_key in input_dict.keys() and old_key != new_key:
            input_dict[new_key] = input_dict.pop(old_key)
    return {key: input_dict[key] for key in output_keys}

def data_process(ring_data_dict, process_type='sleep', user_info:dict=None):
    """interface for processing the ring raw data,

    Args:
        ring_data_dict (dict): ring raw features data,
        process_type (str, optional): call different ML model by this process_type. Defaults to 'sleep'.

    Returns:
        dict: include 'detail' and 'daily_info' keys, detail include extracted features include time series,
                      'daily_info' include summarized data,
    """
    if process_type == 'sleep':
        features_pre = process(ring_data_dict)
        # calculate daily info based on features
        features, daily_info = sleep_model(time_filter_feature(features_pre, is_sleep=True), sleep_latency=10,
                                           n_class=4, )
        detail_keys = ['time', 'hr_mean', 'hrv_mean', 'sleep', ]
        model_keys = ["start_time", "end_time", "total_sleep_time", "REM_time", "n1_time", "n2_time", "n3_time",
                      "sleep_score", "nap_time"]
        daily_keys = [
            "sleep_start_time",
            "sleep_end_time",
            "sleep_total_time",
            "sleep_rem_time",
            "sleep_n1_time",
            "sleep_n2_time",
            "sleep_n3_time",
            "sleep_score",
            "sleep_nap_time"
        ]
        daily_info = inplace_dict_keys(daily_info, model_keys, daily_keys)
    elif process_type == 'feature':
        features = process(ring_data_dict)
        detail_keys = features.keys()
        daily_keys = []
        daily_info = {}
        # calculate daily info based on features

    elif process_type == 'activity':
        features = process(ring_data_dict)
        detail_keys = ['time', 'actigraph', 'calorie', 'steps']
        # calculate daily info based on features
        features, daily_info = activity_model(time_filter_feature(features, is_sleep=False),user_info=user_info)
        daily_keys = [
            "activity_score",
            "activity_calories",
            "activity_steps",
        ]
    elif process_type == 'health':
        features = process(ring_data_dict)
        detail_keys = ['time', 'hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']
        # calculate daily info based on features
        features, daily_info = health_model(time_filter_feature(features, is_sleep=False))
        daily_keys = [
            "health_score",
            "health_hr",
            "health_hrv",
            "health_stress",
            "health_spo2",
            "health_temperature",
            "health_blood_pressure"
        ]
    else:
        return {'detail': {}, 'daily_info': {}}

    return {'detail': {key: features[key] for key in detail_keys},
            'daily_info': {key: daily_info[key] for key in daily_keys}}


def sleep_model(features_input_dict, sleep_latency, n_class=4, classify_features=['hrv_mean', 'hr_mean'],
                cluster_interval=3):
    # features is a 2D array, get each features according to the key index, using dictionary should be better
    time_feature = features_input_dict['time']
    sleep_time_features = features_input_dict['sleep']  # storing how much time user in stable state in each 5 minutes
    sleep_stage_features_out = sleep_time_features.copy()  # for output the sleep prediction
    HR_features = features_input_dict['hr_mean']
    HRv_features = features_input_dict['hrv_mean']
    temperature_features = features_input_dict['T']
    valid = features_input_dict['valid']

    # get the length of the features
    num_one_feature = len(time_feature)
    sleep_trip_index = []  # store the sleep trip information
    sleep_features = []  # store the features that input to Classification model, only the samples in the sleep trip is input to the model
    sleep_index = []  # store the index of the sample that input to Classification model,  only the samples in the sleep trip is input to the model

    sleep_start = False  # current sample, whether the sleep trip starts or not
    sleep_start_last = False  # is last sample is in a sleep trip, used to check whether it is time to end a sleep trip

    sleep_count = 0  # sleep_count for sleep count, the count will trigger the start of a sleep trip
    awake_count = 0  # awake_count for awake count, the count will trigger the stop of a sleep trip

    sleep_last = sleep_time_features[0]  # sleep time of previous sample
    time_last_sample = time_feature[0]

    sleep_count_plot = [[], []]  # count and is_sleep, only for plot purpose
    wake_count_plot = [[], []]  # count and is_awake, only for plot purpose

    # Go through all the samples if there are more than 2 samples
    if num_one_feature > 1:
        for k in range(1, num_one_feature):
            # if current sample is not wearing or in charging
            if not valid[k] or temperature_features[k] < 28:
                # set the sleep time of this sample to be 0
                sleep_time_features[k] = 0
                # set the value for output to be -1, means awake, so it will not be counted as sleep
                sleep_stage_features_out[k] = -1

            sleep_current = sleep_time_features[k]  # current sample, get the sleep time
            time_current_sample = time_feature[k]
            # if current sample is stabled for sample_interval (5 min), considering start trip count
            # if sleep_current == sample_interval:
            if sleep_current > 0:
                # if last sample is also stable for sample_interval, add the sleep_counter for triggering the sleep trip
                if sleep_last == 0 or (time_current_sample - time_last_sample).total_seconds() / 60 > 30:
                    sleep_count, awake_count = 0, 0
                # if last sample is not stable for sample_interval, so now is a changing point, clear all the counter
                else:
                    sleep_count += sleep_current
            # if current sample is NOT stabled for sample_interval (5 min), considering stop count
            else:
                # if last sleep time is not stable for sample_interval minutes, add the wake_counter for triggering ending the sleep trip
                if sleep_last > 0 or (time_current_sample - time_last_sample).total_seconds() / 60 > 30:
                    sleep_count, awake_count = 0, 0
                # if last sleep time is sample_interval minutes, so now is a changing point, clear the count
                else:
                    awake_count += (time_current_sample - time_last_sample).total_seconds() / 60

            if sleep_count >= int(sleep_latency):
                sleep_start = True
            if awake_count >= sleep_latency or (time_current_sample - time_last_sample).total_seconds() / 60 > 30:
                sleep_start = False

            # store the current sleep time as sleep_last, for comparing with next sample
            sleep_last = sleep_current
            time_last_sample = time_current_sample

            if sleep_start:
                if not sleep_start_last:  # if it is changing from wake to sleep state, then add all the converting data in latency period to the prediction input
                    if sleep_current > 0:
                        sleep_features.append([features_input_dict[m][k] for m in classify_features])
                        sleep_index.append(k)
                    else:
                        sleep_stage_features_out[k] = -1
                        sleep_stage_features_out.append(-1)
                        sleep_time_features[k] = 0

                else:  # otherwise, only add the current status to the prediction input
                    # if the original sleep detection thinks this epoch is not in sleep, not add it to analysis
                    if sleep_current > 0:
                        sleep_features.append([features_input_dict[m][k] for m in classify_features])
                        sleep_index.append(k)
                    else:
                        sleep_stage_features_out[k] = -1
                        sleep_time_features[k] = 0
            else:
                sleep_stage_features_out[k] = -1
                # sleep_time_features[k] = 0

            if (not sleep_start) and sleep_start_last:  # if it is changing from sleep to awake
                # already removed the time during latency time
                if len(sleep_features) > n_class:
                    if (time_feature[sleep_index[-1]] - time_feature[sleep_index[0]]).total_seconds() / 60 > 30:
                        stages_classified = sleep_KMean(sleep_features, n=n_class, classify_features=classify_features)
                        # calculate the total sleep time from raw data
                        sleep_time_window = 0
                        # print(f"len(sleep_features): {len(sleep_features)}")
                        for n in range(len(sleep_features)):
                            sleep_time_window += sleep_time_features[sleep_index[n]]
                            # print(f"sleep time {sleep_time_features[sleep_index[n]]}")
                        # print(f"sleep time: {sleep_time_window}")

                        for n in range(len(stages_classified)):
                            # sleep_time_features[sleep_index[n]] = stages_classified[n]
                            sleep_stage_features_out[sleep_index[n]] = stages_classified[n]  # save the analysis results

                        sleep_trip_index.append([sleep_index[0], sleep_index[-1], sleep_time_window])
                    sleep_features = []
                    sleep_index = []
                else:
                    sleep_features = []
                    sleep_index = []

            sleep_start_last = sleep_start

            sleep_count_plot[0].append(sleep_count)
            sleep_count_plot[1].append(sleep_start)
            wake_count_plot[0].append(awake_count)

    if len(sleep_features) > n_class:
        if (time_feature[sleep_index[-1]] - time_feature[sleep_index[0]]).total_seconds() / 60 > 30:
            stages_classified = sleep_KMean(sleep_features, n=n_class, classify_features=classify_features)
            # calculate the total sleep time from raw data
            sleep_time_window = 0
            for n in range(len(stages_classified)):
                sleep_time_window += sleep_time_features[n]

            for n in range(len(stages_classified)):
                sleep_stage_features_out[sleep_index[n]] = stages_classified[n]
            sleep_trip_index.append([sleep_index[0], sleep_index[-1], sleep_time_window])

    if len(sleep_trip_index) > 0:

        sleep_cluster = []
        current_cluster = [0, 0, 0]
        # Get the cluster information
        for i, k in enumerate(sleep_trip_index):
            # For analyzing the first sleep trip
            print(f"sleep cluster: {sleep_cluster}, current cluster: {current_cluster}, {current_cluster[0] == 0}")
            if current_cluster[0] == 0:
                current_cluster[0] = k[0]
                current_cluster[1] = k[1]
                current_cluster[2] = math.floor((time_feature[k[1]] - time_feature[k[0]]).total_seconds() / 60)
                print(f"sleep cluster: {sleep_cluster}, current cluster: {current_cluster}")
            else:
                print(
                    f"interval: {math.floor((time_feature[k[0]] - time_feature[current_cluster[1]]).total_seconds() / 60)} {math.floor((time_feature[k[0]] - time_feature[current_cluster[1]]).total_seconds() / 60) < 60 * cluster_interval}")
                if math.floor((time_feature[k[0]] - time_feature[current_cluster[
                    1]]).total_seconds() / 60) < 60 * cluster_interval:  # successive interval less than 2 hours
                    current_cluster[1] = k[1]
                    current_cluster[2] = current_cluster[2] + math.floor(
                        (time_feature[k[1]] - time_feature[k[0]]).total_seconds() / 60)
                else:
                    print(f"Updating sleep cluster: {sleep_cluster}, current cluster: {current_cluster}")
                    sleep_cluster.append(current_cluster.copy())
                    print(f"Updating sleep cluster: {sleep_cluster}, current cluster: {current_cluster}")
                    # reset the temporary buffer to current sleep trip
                    current_cluster[0] = k[0]
                    current_cluster[1] = k[1]
                    current_cluster[2] = math.floor((time_feature[k[1]] - time_feature[k[0]]).total_seconds() / 60)
        print(f"remaining cluster: {current_cluster[0] > 0}, current cluster: {current_cluster}")
        if current_cluster[0] > 0:
            sleep_cluster.append(current_cluster.copy())
        print(f"Updating sleep cluster: {sleep_cluster}, current cluster: {current_cluster}")
        sleep_cluster_sorted = sorted(sleep_cluster, key=lambda x: x[2], reverse=True)
        # Finished clustering

        # 1.  Only output the longest sleep
        sleep_out_trip = sleep_cluster_sorted[0]
        try:
            time_feature_output = time_feature[sleep_out_trip[0] - 2:sleep_out_trip[1] + 1]
            HR_features_output = HR_features[sleep_out_trip[0] - 2:sleep_out_trip[1] + 1]
            HRv_features_output = HRv_features[sleep_out_trip[0] - 2:sleep_out_trip[1] + 1]
            sleep_stage_features_output = [-1] * 2 + sleep_stage_features_out[sleep_out_trip[0]:sleep_out_trip[1]] + [
                -1]
        except:
            time_feature_output += time_feature[sleep_out_trip[0]:sleep_out_trip[1] + 1]
            HR_features_output += HR_features[sleep_out_trip[0]:sleep_out_trip[1] + 1]
            HRv_features_output += HRv_features[sleep_out_trip[0]:sleep_out_trip[1] + 1]
            sleep_stage_features_output += sleep_stage_features_out[sleep_out_trip[0]:sleep_out_trip[1]] + [-1]

        try:
            start_time_trip = time_feature[sleep_out_trip[0]] - timedelta(
                minutes=sleep_time_features[sleep_out_trip[0] - 2])
        except:
            start_time_trip = time_feature[sleep_out_trip[0]] - timedelta(
                minutes=sleep_time_features[sleep_out_trip[0]])

        try:
            end_time_trip = time_feature[sleep_out_trip[1]] - timedelta(
                minutes=sleep_time_features[sleep_out_trip[1]])
        except:
            end_time_trip = time_feature[sleep_out_trip[1]] - timedelta(minutes=sleep_time_features[sleep_out_trip[1]])

        total_sleep_time = round((end_time_trip - start_time_trip).total_seconds() / 60)
        REM_time = sum(
            [sleep_time_features[kk] if sleep_stage_features_out[kk] == 0 else 0 for kk in
             range(sleep_out_trip[0], sleep_out_trip[1] + 1)])
        n1_time = sum(
            [sleep_time_features[kk] if sleep_stage_features_out[kk] == 1 else 0 for kk in
             range(sleep_out_trip[0], sleep_out_trip[1] + 1)])
        n2_time = sum(
            [sleep_time_features[kk] if sleep_stage_features_out[kk] == 2 else 0 for kk in
             range(sleep_out_trip[0], sleep_out_trip[1] + 1)])
        n3_time = sum(
            [sleep_time_features[kk] if sleep_stage_features_out[kk] == 3 else 0 for kk in
             range(sleep_out_trip[0], sleep_out_trip[1] + 1)])

        # 2.  Get the nap information if there is nap
        nap_total_time = 0
        if len(sleep_cluster_sorted) > 1:
            nap_trip = sleep_cluster_sorted[1]
            try:
                nap_start_time_trip = time_feature[nap_trip[0]] - timedelta(
                    minutes=sleep_time_features[nap_trip[0] - 2])
            except:
                nap_start_time_trip = time_feature[nap_trip[0]] - timedelta(
                    minutes=sleep_time_features[nap_trip[0]])

            try:
                nap_end_time_trip = time_feature[nap_trip[1]] - timedelta(
                    minutes=sleep_time_features[nap_trip[1]])
            except:
                nap_end_time_trip = time_feature[nap_trip[1]] - timedelta(
                    minutes=sleep_time_features[nap_trip[1]])
            nap_total_time = round((nap_end_time_trip - nap_start_time_trip).total_seconds() / 60)

        detail_out = {
            "time": time_feature_output,
            "hr_mean": HR_features_output,
            "hrv_mean": HRv_features_output,
            "sleep": sleep_stage_features_output,
        }
        print(f"sleep_time_features:len= {len(sleep_time_features)}, ")
        sleep_s = round(100 * sum(
            [REM_time, n1_time, n2_time, n3_time]) / total_sleep_time) if total_sleep_time / 480 > 1 else round(
            100 * sum([REM_time, n1_time, n2_time, n3_time]) / 480)
        daily_out = {
            "start_time": start_time_trip,
            "end_time": end_time_trip,
            "total_sleep_time": total_sleep_time,
            "REM_time": REM_time,
            "n1_time": n1_time,
            "n2_time": n2_time,
            "n3_time": n3_time,
            "efficiency": sum([REM_time, n1_time, n2_time, n3_time]) / total_sleep_time,
            "sleep_score": linear_score_model(sleep_s, (0, 0), (100, 100)),
            "nap_time": nap_total_time
        }
    else:
        detail_out = {
            "time": [],
            "hr_mean": [],
            "hrv_mean": [],
            "sleep": [],
        }
        daily_out = {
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
        }

    return detail_out, daily_out


def process(features_ring_dict, smooth_window=10, valid_latency=30, HR_calibration=23.5 / 25):
    # Get features from the input dict
    time0 = features_ring_dict['time']
    if not isinstance(time0[0], datetime):
        time = [pd.to_datetime(k) for k in time0]
    else:
        time = time0

    hr = [HR_calibration * k for k in features_ring_dict['hr']]
    hrv = features_ring_dict['hrv']
    r = features_ring_dict['r']
    dc = features_ring_dict['dc']
    zc = features_ring_dict['zc']
    steps = features_ring_dict['steps']
    actI = features_ring_dict['actI']
    sleep_f = features_ring_dict['sleep_f']
    wear = features_ring_dict['wearing']
    chg = features_ring_dict['chg']
    temperature = features_ring_dict['T']
    if "lf_hf" in features_ring_dict.keys():
        lf_hf = features_ring_dict['lf_hf']

    # Get the valid check tag
    valid = get_valid(time, wear, chg, dc, valid_latency)
    # Define the lambda function that sets the invalid data to 0
    remove_invalid = lambda feature: [valid[i] * k for i, k in enumerate(feature)]
    hr = remove_invalid(hr)
    hrv = remove_invalid(hrv)
    r = remove_invalid(r)
    dc = remove_invalid(dc)
    zc = remove_invalid(zc)
    steps = remove_invalid(steps)
    if "lf_hf" in features_ring_dict.keys():
        lf_hf = remove_invalid(lf_hf)

    # 1. First stage process, getting features from the raw ring-data, processed
    spo2 = get_Spo2(r, dc)
    hr_mean, hr_max, hr_min = smooth(time, hr, smooth_window)
    hrv_mean, hrv_max, hrv_min = smooth(time, hrv, smooth_window)
    spo2_mean, spo2_max, spo2_min = smooth(time, spo2, smooth_window)
    if "lf_hf" in features_ring_dict.keys():
        lf_hf_mean = lf_hf
    #     lf_hf_mean, lf_hf_max, lf_hf_min  = smooth(time, lf_hf, 10)

    # Use another dict to save the features after process
    features_processed_dict = {
        'time': time,
        'hr_mean': remove_invalid(hr_mean),
        'hr_max': remove_invalid(hr_max),
        'hr_min': remove_invalid(hr_min),
        'hrv_mean': remove_invalid(hrv_mean),
        'hrv_max': remove_invalid(hrv_max),
        'hrv_min': remove_invalid(hrv_min),
        'spo2_mean': remove_invalid(spo2_mean),
        'spo2_max': remove_invalid(spo2_max),
        'spo2_min': remove_invalid(spo2_min),
        'actigraph': zc,
        'sleep': sleep_f,
        'calorie': remove_invalid(steps),
        'steps': remove_invalid(steps),
        'T': remove_invalid(temperature),
        'wear': wear,
        'valid': valid,
        'dc': dc
    }
    if "lf_hf" in features_ring_dict.keys():
        features_processed_dict['lf_hf'] = remove_invalid(lf_hf_mean)
    return features_processed_dict


# this is for pre_process of the HR, HRv, SPO2, actIntensity, temperature
def smooth(time, data, window_time=10):
    data_mean = []
    data_max = []
    data_min = []

    num_data = len(data)
    data_mean.append(data[0])
    data_min.append(data[0])
    data_max.append(data[0])
    i = 1

    while i < num_data:
        window_start_time = time[i]
        window_end_time = time[i]
        j = i
        window_data = []
        while (window_end_time - window_start_time).total_seconds() / 60 < window_time and j < num_data:
            if data[j] > 0:
                window_data.append(data[j])
            window_end_time = time[j]
            j += 1
        if len(window_data) > 0:
            data_mean.append(sum(window_data) / len(window_data))
            data_min.append(min(window_data))
            data_max.append(max(window_data))
        else:
            last = data_mean[-1]
            data_mean.append(last)
            last = data_min[-1]
            data_min.append(last)
            last = data_max[-1]
            data_max.append(last)
        i += 1

    return data_mean, data_max, data_min


def get_valid(time, wear, chg, dc, valid_latency):
    valid = [0 for i in wear]
    valid[0] = wear[0] > 0 and chg[0] == 0
    valid_count = 0
    invalid_count = 0
    valid_start = False
    valid_last = False
    time_last = time[0]

    index_buffer = []
    valid_start_last = False
    if len(wear) > 1:
        for i in range(1, len(wear)):
            time_current = time[i]
            valid_current = wear[i] > 0 and chg[i] == 0 and dc[i] < 65000
            if valid_current:
                if valid_last:
                    valid_count += (time_current - time_last).total_seconds() / 60
                    index_buffer.append(i)
                else:
                    valid_count, invalid_count = 0, 0
                    index_buffer.clear()
            else:
                invalid_count += (time_current - time_last).total_seconds() / 60

            valid_last = valid_current
            time_last = time_current

            if valid_count >= valid_latency:
                valid_start = True
            if invalid_count > 0:
                valid_start = False
            if valid_start:
                if not valid_start_last:
                    for j in index_buffer:
                        valid[j] = 1
                valid[i] = 1
            valid_start_last = valid_start
    return valid


def spo2_r(r):
    SPO2 = -3.0 * r + 110
    if SPO2 > 100:
        SPO2 = 100
    return r


def get_Spo2(array_r, array_dc):
    return [spo2_r(k) for k in array_r]


def sleep_KMean(sleep_features, n, classify_features, normalization=True):
    # normalization
    hrv_index = classify_features.index('hrv_mean')

    np_data = np.array(sleep_features)
    for i, k in enumerate(classify_features):
        if i == hrv_index:
            num_data = len(np_data[:, i])
            for j in range(num_data):
                percent = j / num_data
                factor = (0.2 - 1) * percent + 1
                np_data[j, i] = factor * np_data[j, i]
        if normalization:
            if(max(np_data[:, i])>0):
                np_data[:, i] = (np_data[:, i] - min(np_data[:, i])) / max(np_data[:, i])

    clustering = KMeans(n_clusters=n, random_state=100)
    clustering.fit(np_data)
    y = clustering.predict(np_data)
    hrv_mean = [0] * n
    hrv_mean_n = [0] * n
    for k in range(len(y)):
        hrv_mean[y[k]] += sleep_features[k][hrv_index]
        hrv_mean_n[y[k]] += 1
    for i in range(n):
        hrv_mean[i] = hrv_mean[i] / hrv_mean_n[i] if hrv_mean_n[i] > 0 else 0
    label_class = sorted(enumerate(hrv_mean), key=lambda i: i[1], reverse=False)
    new_label = [k[0] for k in label_class]
    y_out = [new_label.index(k) for k in y]
    array_sleep_stage = y_out
    return array_sleep_stage





def convert_to_ML_feature(db_features, influx_db=False):
    ring_raw_data = pd.DataFrame(db_features)
    if influx_db:
        db_features = ['_time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'acti', 'temperature', 'sleep_f', 'wearing_f', 'chg', 'lf_hf']
        python_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'actI', 'T', 'sleep_f', 'wearing', 'chg', 'lf_hf']
    else:
        db_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'acti', 'temperature', 'sleep_f', 'wearing_f', 'chg']
        python_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'actI', 'T', 'sleep_f', 'wearing', 'chg']
    rename_df_column = lambda df, select_features, output_feature_names: df[select_features].rename(
        columns=dict(zip(select_features, output_feature_names)))
    ring_raw_data = rename_df_column(ring_raw_data, db_features, python_features).copy()
    return ring_raw_data.to_dict('list')


def change_to_local_time(df, timedelta=540):
    import datetime
    tz_info = datetime.timezone(datetime.timedelta(minutes=timedelta))
    iso_time_str = lambda df_series: df_series.apply(
        lambda d: pd.Timestamp(d, tz=datetime.timezone.utc).replace(microsecond=0).tz_convert(tz_info).isoformat())
    df['time'] = iso_time_str(df['time'])
    return df

def generate_query_range(day_list, time_zone_offset_mins):
    # input: day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a list of query range in the format of [(start_time, end_time),...], start with preivous 20pm to today's 23:59pm
    import datetime
    if day_list is None:
        return None
    if isinstance(day_list, str):
        day_list = [day_list]
    tz_info = datetime.timezone(datetime.timedelta(minutes=time_zone_offset_mins))
    offset_local_time = lambda day, offset: pd.Timestamp(day, tz=tz_info) + pd.Timedelta( offset )
    query_range = [(offset_local_time(one_day, '-4h').isoformat(),offset_local_time(one_day, '+23h59m').isoformat())for one_day in day_list]
    return query_range

def spilt_df_with_day_list(df, day_list, time_zone_offset_mins, to_feature_list=False):
    # input: df: a dataframe with a column named 'time'
    #        day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a dictionary of dataframe with key as day string and value as dataframe
    df_list = {}
    query_range = generate_query_range(day_list, time_zone_offset_mins)
    if query_range is None:
        return None
    for i in range(len(query_range)):
        print('queried df with time range:', query_range[i])
        one_df = df.query('time>=\'{}\' and time<\'{}\''.format(query_range[i][0], query_range[i][1])).copy().reset_index(drop=True)
        if to_feature_list:
            df_list[day_list[i]] = one_df.to_dict('list')
        else:
            df_list[day_list[i]] = one_df
    return df_list

def get_influx_db_feature(csv_file_name, day_list, local_time_zone_minus):
    time_zone_mins = local_time_zone_minus
    db_raw_data = pd.read_csv(csv_file_name)
    df = pd.DataFrame(convert_to_ML_feature(db_raw_data, influx_db=True))
    df = change_to_local_time(df, time_zone_mins)
    df_list = spilt_df_with_day_list(df, day_list, time_zone_mins, to_feature_list=True)
    return df_list
    
    # features = df_list['2023-01-31'].to_dict('list')


if __name__ == "__main__":
    # db_raw_data = pd.read_csv("demo_data/include_invalid.csv")
    # # db_raw_data = db_raw_data.query('time>=\'2022-10-27 11:00:00+0000\' and time<\'2022-10-28 14:00:00+0000\'')
    # db_raw_data = db_raw_data.query('time>=\'2022-11-17 11:00:00+0000\' and time<\'2022-11-18 14:59:00+0000\'')
    # db_raw_data = change_to_local_time(db_raw_data)
    # # db_raw_data['wearing'] = 1
    # # db_raw_data['sleep_f'] = 1
    # features = convert_to_ML_feature(db_raw_data)

    # New influx db data preprocessing
    # time_zone_mins = 540
    # db_raw_data = pd.read_csv("demo_data/soxai_app_233.csv")
    # df = pd.DataFrame(convert_to_ML_feature(db_raw_data, influx_db=True))
    # df = change_to_local_time(df, time_zone_mins)
    # df_list = spilt_df_with_day_list(df, ['2023-01-31', '2023-02-01'], time_zone_mins)
    # print(df_list['2023-01-31'].head())
    # features = df_list['2023-01-31'].to_dict('list')

    # New influx db data preprocessing with one function, please download the csv file from influx db first
    feature_list = get_influx_db_feature("demo_data/soxai_app_233.csv", ['2023-01-31', '2023-02-01'], 540)
    features = feature_list['2023-02-01']

    # Another example 
    # feature_list = get_influx_db_feature("demo_data/OZhZ0PH5ELQXvcHQGbFeTM3aV3H2.csv", [ '2023-02-22', '2023-02-23'], 540)
    # features = feature_list['2023-02-22']

    daily_info = {}
    # TODO: sleep processing time range is 0-24
    plot_data(data_process(features, 'feature'))
    sleep_data = data_process(features, 'sleep')
    plot_data(sleep_data)
    daily_info.update(sleep_data['daily_info'])

    # TODO: health and activity processing time range is 0-24
    health_data = data_process(features, 'health')
    plot_data(health_data)
    daily_info.update(health_data['daily_info'])

    user_info = {'step_goal':3000 ,'weight':100}
    act_data = data_process(features, 'activity', user_info)
    plot_data(act_data)
    daily_info.update(act_data['daily_info'])

    daily_info['qol_score'] = int(
        np.mean([daily_info['sleep_score'], daily_info['activity_score'], daily_info['health_score']]))

    # print(daily_info)
    # pd.DataFrame(health_data['detail']).plot(x='time',subplots=True,figsize=(12,8))
    plt.show()