import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import json
from SOXAI_SDK import data_process
# from DM_developing import data_process
import numpy as np
import pandas as pd
import os 

model_kinds = ['feature', 'sleep', 'activity', 'health']

test_num = {
    'data': 3,
    'process': 4,
    'sleep': 4,
    'activity': 1,
    'health': 0,
}

user_info = {'step_goal': 3000 , 'weight': 100}

current_dir = os.path.dirname(__file__)

# Load json files.
for kind in test_num.keys():
    for i in range(1, test_num[kind]+1):
        with open('{0}/json/{1}/data_{2}.json'.format(current_dir, kind, i)) as f:
            exec_command = 'json_' + kind + '_' + str(i) + '=json.load(f)'
            exec(exec_command)

detail_keys = { 
    'feature': ['time', 'hr_mean', 'hr_max', 'hr_min', 'hrv_mean', 'hrv_max', 'hrv_min', 'spo2_mean', 'spo2_max', 'spo2_min', 'actigraph', 'sleep', 'calorie', 'steps', 'T', 'wear', 'valid', 'dc', 'lf_hf', 'act_mlc'],
    'activity': ['time', 'actigraph', 'calorie', 'steps', 'act_mlc'],
    'health': ['time', 'hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T'],
    'sleep': ['time', 'hr_mean', 'hrv_mean', 'respiration', 'ahi',  'sleep', 'sleep_1min']
}

daily_info_keys = {
    'activity': ['activity_score', 'activity_calories', 'activity_steps', 'activity_ree_calories'],
    'health': ["health_score", "health_hr", "health_hr_min", "health_hr_max", "health_hrv", "health_hrv_min", "health_hrv_max", "health_stress", "health_stress_min","health_stress_max", "health_spo2", "health_spo2_min", "health_spo2_max", "health_temperature", "health_temperature_min", "health_temperature_max", "health_blood_pressure"],
    'sleep': [
        "sleep_start_time",
        "sleep_start_time_include_latency", # added
        "sleep_end_time",
        "sleep_total_time",
        "sleep_total_time_include_latency", # added
        "sleep_rem_time",
        "sleep_n1_time",
        "sleep_n2_time",
        "sleep_n3_time",
        "sleep_score",
        "sleep_nap_time",
        "sleep_nap_data",
        "sleep_hr_mean",
        "sleep_hr_min",
        "sleep_hrv_mean",
        "sleep_respiration_rate",
        "sleep_ahi_max",
        "sleep_latency",
        "sleep_awake_time",
        "sleep_awake_time_include_latency", # added
        "sleep_total_time_exclude_awake",
        "sleep_light_time",
        "sleep_deep_time",
        "sleep_efficiency_include_latency",  # added
        "sleep_spo2_mean",
        "sleep_spo2_min",
        "sleep_spo2_max",
    ]
}

activity_cluster_keys = ['start_time', 'end_time', 'duration', 'type', 'calories', 'calories_per_minute', 'distance', 'mean']

# by_1min_sleep_list = [
#     [np.nan, np.nan, np.nan, np.nan, np.nan], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [2, 2, 2, 2, 2], [2, 2, 2, 2, 2], [2, 2, 2, 3, 3],
#     [3, -1, -1, -1, -1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0], [0, 0, 3, 3, 3], [2, 2, 2, 2, 2], [2, 2, np.nan, np.nan, np.nan]
# ]

by_1min_sleep_list = [
    [-1, -1, -1, -1, -1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [2, 2, 2, 2, 2], [2, 2, 2, 2, 2], [2, 2, 2, 3, 3],
    [3, -1, -1, -1, -1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0], [0, 0, 3, 3, 3], [2, 2, 2, 2, 2], [2, 2, -1, -1, -1]
]


def test_sleep_time_consistency():
    sleep_data = data_process(json_sleep_4, 'sleep')
    start_time = sleep_data['daily_info']['sleep_start_time']
    end_time = sleep_data['daily_info']['sleep_end_time']
    total_time = sleep_data['daily_info']['sleep_total_time']

    light_time = sleep_data['daily_info']['sleep_n1_time'] + sleep_data['daily_info']['sleep_n2_time']
    deep_time = sleep_data['daily_info']['sleep_n3_time']
    rem_time = sleep_data['daily_info']['sleep_rem_time']

    # test sleep total time consistency
    time_delta = pd.Timestamp(end_time) - pd.Timestamp(start_time)
    time_delta_minutes = time_delta.total_seconds() / 60
    assert time_delta_minutes == total_time

    # test sleep_total_time_exclude_awake consistency
   
    sleep_total_time_exclude_awake = total_time - sleep_data['daily_info']['sleep_awake_time']
    assert sleep_total_time_exclude_awake == sleep_data['daily_info']['sleep_total_time_exclude_awake']
    sleep_total_time_exclude_awake = deep_time + light_time + rem_time
    assert sleep_total_time_exclude_awake == sleep_data['daily_info']['sleep_total_time_exclude_awake']

    latency = sleep_data['daily_info']['sleep_latency']
    awake_time = sleep_data['daily_info']['sleep_awake_time']

    # test sleep_total_time_include_latency consistency
    sleep_total_time_include_latency = deep_time + light_time + rem_time + awake_time + latency
    assert sleep_total_time_include_latency == sleep_data['daily_info']['sleep_total_time_include_latency']
    sleep_total_time_include_latency = total_time + latency
    assert sleep_total_time_include_latency == sleep_data['daily_info']['sleep_total_time_include_latency']

    # test sleep_start_time_include_latency consistency
    sleep_start_time_include_latency = pd.Timestamp(start_time) - pd.Timedelta(minutes=latency)
    assert sleep_start_time_include_latency == sleep_data['daily_info']['sleep_start_time_include_latency']
    sleep_start_time_include_latency = pd.Timestamp(end_time) - pd.Timedelta(minutes=sleep_total_time_include_latency)
    assert sleep_start_time_include_latency == sleep_data['daily_info']['sleep_start_time_include_latency']

    # test awake_time_include_latency consistency
    awake_time_include_latency = sleep_data['daily_info']['sleep_total_time_include_latency'] - sleep_total_time_exclude_awake
    assert awake_time_include_latency == sleep_data['daily_info']['sleep_awake_time_include_latency']
    awake_time_include_latency = sleep_total_time_include_latency - deep_time - light_time - rem_time
    assert awake_time_include_latency == sleep_data['daily_info']['sleep_awake_time_include_latency']

    # test sleep_efficiency_include_latency consistency
    sleep_efficiency_include_latency = sleep_total_time_exclude_awake / sleep_total_time_include_latency
    assert sleep_efficiency_include_latency == sleep_data['daily_info']['sleep_efficiency_include_latency']


def test_daily_info_data():
    # Normal data.
    # Confirm each model outputs necessary detail keys.
    assert list(data_process(json_data_1, 'feature')['detail'].keys()) == detail_keys['feature']
    print(f"json_data_1 : {json_data_1}")
    print(f"result : {data_process(json_data_1, 'activity', user_info)}")
    assert list(data_process(json_data_1, 'activity', user_info)['detail'].keys()) == detail_keys['activity']
    assert list(data_process(json_data_1, 'sleep')['detail'].keys()) == detail_keys['sleep']

    # Confirm each model outputs necessary daily_info keys.
    assert list(data_process(json_data_1, 'activity', user_info)['daily_info'].keys()) == daily_info_keys['activity']
    assert list(data_process(json_data_1, 'health')['daily_info'].keys()) == daily_info_keys['health']
    assert list(data_process(json_data_1, 'sleep')['daily_info'].keys()) == daily_info_keys['sleep']

    # Only one data.
    # Confirm each model outputs necessary detail keys.
    assert list(data_process(json_data_2, 'feature')['detail'].keys()) == detail_keys['feature']
    assert list(data_process(json_data_2, 'activity', user_info)['detail'].keys()) == detail_keys['activity']
    assert list(data_process(json_data_2, 'health')['detail'].keys()) == detail_keys['health']
    assert list(data_process(json_data_2, 'sleep')['detail'].keys()) == detail_keys['sleep']

    # Confirm each model outputs necessary daily_info keys.
    assert list(data_process(json_data_2, 'activity', user_info)['daily_info'].keys()) == daily_info_keys['activity']
    assert list(data_process(json_data_2, 'health')['daily_info'].keys()) == daily_info_keys['health']
    assert list(data_process(json_data_2, 'sleep')['daily_info'].keys()) == daily_info_keys['sleep']

    # Check sleep model's output. 
    assert data_process(json_data_2, 'sleep')['daily_info']['sleep_start_time'] is None
    assert data_process(json_data_2, 'sleep')['daily_info']['sleep_end_time'] is None


def test_activity():
    # All time charging.
    for key in detail_keys['activity']:
        if key == "time":
            continue
        for item in data_process(json_process_1, 'activity', user_info)['detail'][key]:
            assert np.isnan(item) == True

    # Not charging not continue 30 min.
    for key in detail_keys['activity']:
        if key == "time":
            continue
        for item in data_process(json_process_2, 'activity', user_info)['detail'][key]:
            assert np.isnan(item) == True

    # Not charging continues 30 min. Charging 3 points are invalid.
    for key in detail_keys['activity']:
        if key == "time":
            continue
        for item in data_process(json_process_3, 'activity', user_info)['detail'][key][:3]:
            assert np.isnan(item) == True
        for item in data_process(json_process_3, 'activity', user_info)['detail'][key][3:]:
            # for act_mlc
            if type(item) == list:
                continue
            assert np.isnan(item) == False
    
    # Activity_cluster exist.
    activity_cluster = data_process(json_activity_1, 'activity', user_info, is_activity_category=True)['activity_category']
    assert list(activity_cluster[0].keys()) == activity_cluster_keys
    assert activity_cluster[0]['start_time'] == '2022-10-16T15:10:00+00:00'
    assert activity_cluster[0]['end_time'] == '2022-10-16T15:40:00+00:00'


def test_sleep():
    # Test 2024-11-18T21:15:00+09:00 - 2024-11-18T23:55:00+09:00
    result_1 = data_process(json_sleep_1, "sleep", query_day="2024-11-19")
    assert result_1["detail"]["time"][0] == pd.Timestamp(
        "2024-11-18 21:50:00+0900", tz="UTC+09:00"
    )  # First time
    assert result_1["detail"]["time"][-1] == pd.Timestamp(
        "2024-11-18 23:55:00+0900", tz="UTC+09:00"
    )  # Last time
    assert result_1["daily_info"]["sleep_start_time"] == pd.Timestamp(
        "2024-11-18 22:24:00+0900", tz="UTC+09:00"
    )
    assert result_1["daily_info"]["sleep_end_time"] == pd.Timestamp(
        "2024-11-18 23:55:00+0900", tz="UTC+09:00"
    )

    # Test 2024-11-19T21:15:00+09:00 - 2024-11-19T23:55:00+09:00
    timestamp_keys = ["sleep_start_time", "sleep_end_time", "sleep_start_time_include_latency"]
    result_2 = data_process(json_sleep_2, "sleep", query_day="2024-11-19")
    assert result_2["detail"] == {key: [] for key in detail_keys["sleep"]}
    assert result_2["daily_info"] == {
        key: [] if key == "sleep_nap_data" else (0 if key not in timestamp_keys else None)
        for key in daily_info_keys["sleep"]
    }

    # Test 2024-11-19T12:35:00+09:00 - 2024-11-19T23:55:00+09:00
    result_3 = data_process(json_sleep_3, "sleep", query_day="2024-11-19")
    assert result_3["detail"]["time"][0] == pd.Timestamp(
        "2024-11-19 13:25:00+0900", tz="Asia/Tokyo"
    )  # First time
    assert result_3["detail"]["time"][-1] == pd.Timestamp(
        "2024-11-19 14:45:00+0900", tz="Asia/Tokyo"
    )  # Last time
    assert result_3["daily_info"]["sleep_start_time"] == pd.Timestamp(
        "2024-11-19 13:29:00+0900", tz="Asia/Tokyo"
    )
    assert result_3["daily_info"]["sleep_end_time"] == pd.Timestamp(
        "2024-11-19 14:42:00+0900", tz="Asia/Tokyo"
    )
    assert result_3["daily_info"]["sleep_total_time"] == 73
    assert result_3["daily_info"]["sleep_score"] == 15

    # Test 2024-11-18T20:00:00+09:00 - 2024-11-19T23:55:00+09:00
    result_4 = data_process(json_sleep_4, "sleep", query_day="2024-11-19")
    assert result_4["detail"]["time"][0] == pd.Timestamp(
        "2024-11-19 03:30:00+0900", tz="UTC+09:00"
    )  # First time
    assert result_4["detail"]["time"][-1] == pd.Timestamp(
        "2024-11-19 09:30:00+0900", tz="UTC+09:00"
    )  # Last time
    assert result_4["daily_info"]["sleep_start_time"] == pd.Timestamp(
        "2024-11-19 03:34:00+0900", tz="UTC+09:00"
    )
    assert result_4["daily_info"]["sleep_end_time"] == pd.Timestamp(
        "2024-11-19 09:29:00+0900", tz="UTC+09:00"
    )

def test_health():
    # All time charging.
    for key in detail_keys['health']:
        if key == "time":
            continue
        for item in data_process(json_process_1, 'health', user_info)['detail'][key]:
            assert np.isnan(item) == True

    # Not charging not continue 30 min.
    for key in detail_keys['health']:
        if key == "time":
            continue
        for item in data_process(json_process_2, 'health', user_info)['detail'][key]:
            assert np.isnan(item) == True

    # Not charging continues 30 min. Charging 3 points are invalid.
    for key in detail_keys['health']:
        if key == "time":
            continue
        for item in data_process(json_process_3, 'health', user_info)['detail'][key][:3]:
            assert np.isnan(item) == True
        for item in data_process(json_process_3, 'health', user_info)['detail'][key][3:]:
            assert np.isnan(item) == False
        for item in data_process(json_process_4, 'health', user_info)['detail'][key][:]:
            assert np.isnan(item) == False