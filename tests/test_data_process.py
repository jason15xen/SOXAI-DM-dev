import pytest
import json
from SOXAI_SDK import data_process
# from DM_developing import data_process
import numpy as np
import os 

model_kinds = ['feature', 'sleep', 'activity', 'health']

test_num = {
    'data': 3,
    'process': 3,
    'sleep': 3,
    'activity': 0,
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
    'sleep': ['time', 'hr_mean', 'hrv_mean', 'sleep']
}

daily_info_keys = {
    'activity': ['activity_score', 'activity_calories', 'activity_steps'],
    'health': ["health_score", "health_hr", "health_hr_min", "health_hr_max", "health_hrv", "health_hrv_min", "health_hrv_max", "health_stress", "health_stress_min","health_stress_max", "health_spo2", "health_spo2_min", "health_spo2_max", "health_temperature", "health_temperature_min", "health_temperature_max", "health_blood_pressure"],
    'sleep': ['sleep_start_time', 'sleep_end_time', 'sleep_total_time', 'sleep_rem_time', 'sleep_n1_time', 'sleep_n2_time', 'sleep_n3_time', 'sleep_score', 'sleep_nap_time', 'sleep_hr_mean', 'sleep_hrv_mean']
}

def test_data():
    # Normal data.
    # Confirm each model outputs necessary detail keys.
    assert list(data_process(json_data_1, 'feature')['detail'].keys()) == detail_keys['feature']
    assert list(data_process(json_data_1, 'activity', user_info)['detail'].keys()) == detail_keys['activity']
    assert list(data_process(json_data_1, 'health')['detail'].keys()) == detail_keys['health']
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

    # Empty data.
    for kind in model_kinds:
        with pytest.raises(IndexError):
            data_process(json_data_3, kind)
    
    # None.
    for kind in model_kinds:
        with pytest.raises(TypeError):
            data_process(None, kind)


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
        for item in data_process(json_process_3, 'activity', user_info)['detail'][key][:4]:
            assert np.isnan(item) == True
        for item in data_process(json_process_3, 'activity', user_info)['detail'][key][4:]:
            # for act_mlc
            if type(item) == list:
                continue
            assert np.isnan(item) == False


def test_sleep():
    # All time charging.
    for key in detail_keys['sleep']:
        assert data_process(json_sleep_1, 'sleep')['detail'][key] == []

    # Not charging not continues 30 min.
    for key in detail_keys['sleep']:
        assert data_process(json_sleep_2, 'sleep')['detail'][key] == []

    # Not charging continues 30 min and sleep trip exists.
    for key in detail_keys['sleep']:
        if key == "time":
            continue
        for item in data_process(json_sleep_3, 'sleep')['detail'][key]:
            assert np.isnan(item) == False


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
        for item in data_process(json_process_3, 'health', user_info)['detail'][key][:4]:
            assert np.isnan(item) == True
        for item in data_process(json_process_3, 'health', user_info)['detail'][key][4:]:
            assert np.isnan(item) == False
