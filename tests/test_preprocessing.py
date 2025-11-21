from SOXAI_SDK import TimeFilterFeatures, FeaturesProcess
import pytest
import json
import os 


test_num = {
    'time_filter': 1,
    'data': 3,
    'process': 3
}

current_dir = os.path.dirname(__file__)

# Load json files.
for kind in test_num.keys():
    for i in range(1, test_num[kind]+1):
        with open('{0}/json/{1}/data_{2}.json'.format(current_dir, kind, i)) as f:
            exec_command = 'json_' + kind + '_' + str(i) + '=json.load(f)'
            exec(exec_command)


def test_features_process():
    process = FeaturesProcess()
    # Empty data
    with pytest.raises(IndexError):
        process.fit_transform(json_data_3)
    
    # None
    with pytest.raises(AttributeError):
        process.fit_transform(None)
    
    # All time charging.
    for item in process.fit_transform(json_process_1)['hr_mean']:
        assert item == 0

    # Not charging not continues 30 min.
    for item in process.fit_transform(json_process_2)['hr_mean']:
        assert item == 0
    
    # Not charging continues 30min. First 4 points are invalid.
    for item in process.fit_transform(json_process_3)['hr_mean'][:3]:
        assert item == 0
    for item in process.fit_transform(json_process_3)['hr_mean'][3:]:
        assert item != 0


def test_time_filter_features():
    # sleep_filter: the day before 20:00 ~ the day 19:59 is extracted.
    time_filter_sleep = TimeFilterFeatures(filter_type='sleep')
    data_1 = time_filter_sleep.fit_transform(json_time_filter_1)    
    assert data_1 == time_filtered_feature_sleep

    # not_sleep_filter: the day 00:00 ~ the day 23:59 is extracted.
    time_filter_not_sleep = TimeFilterFeatures(filter_type='day')
    data_2 = time_filter_not_sleep.fit_transform(json_time_filter_1)
    assert data_2 == time_filtered_feature_not_sleep


time_filtered_feature_sleep = {
    'time': ['2023-03-17T20:00:00+09:00', '2023-03-17T20:05:00+09:00', '2023-03-17T23:55:00+09:00', '2023-03-18T00:00:00+09:00', '2023-03-18T00:05:00+09:00', '2023-03-18T00:10:00+09:00', '2023-03-18T19:55:00+09:00', '2023-03-18T20:00:00+09:00'], 
    'hr': [49.0, 48.0, 0.0, 56.0, 0.0, 68.0, 49.0, 48.0], 
    'hrv': [90.0, 120.0, 0.0, 33.0, 0.0, 28.0, 90.0, 120.0], 
    'r': [1.05, 0.0, 0.0, 0.97, 0.0, 0.0, 1.05, 0.0], 
    'dc': [8000.0, 2000.0, 5000.0, 8000.0, 28000.0, 5000.0, 8000.0, 2000.0], 
    'zc': [0, 0, 134, 228, 150, 164, 0, 0], 
    'steps': [0, 0, 0, 0, 11, 0, 0, 0], 
    'actI': [0, 0, 0, 0, 0, 0, 0, 0], 
    'T': [34.125, 34.25, 33.4375, 33.8125, 33.625, 33.9375, 34.125, 34.25], 
    'sleep_f': [5, 5, 5, 0, 1, 0, 5, 5], 
    'wearing': [1, 1, 1, 1, 1, 1, 1, 1], 
    'chg': [0, 0, 0, 0, 0, 0, 0, 0], 
    'lf_hf': [2.38, 2.81, 0.0, 3.46, 0.0, 2.78, 2.38, 2.81],
    'ahi': [0, 0, 0, 0, 0, 0, 0, 0],
    'ppg_config_0': [0, 0, 0, 0, 0, 0, 0, 0],
    'respirate_rate': [0, 0, 0, 0, 0, 0, 0, 0]
}


time_filtered_feature_not_sleep = {
    'time': ['2023-03-18T00:00:00+09:00', '2023-03-18T00:05:00+09:00', '2023-03-18T00:10:00+09:00', '2023-03-18T19:55:00+09:00', '2023-03-18T20:00:00+09:00', '2023-03-18T23:50:00+09:00', '2023-03-18T23:55:00+09:00'], 
    'hr': [56.0, 0.0, 68.0, 49.0, 48.0, 57.0, 60.0], 
    'hrv': [33.0, 0.0, 28.0, 90.0, 120.0, 79.0, 20.0], 
    'r': [0.97, 0.0, 0.0, 1.05, 0.0, 0.0, 0.0], 
    'dc': [8000.0, 28000.0, 5000.0, 8000.0, 2000.0, 3000.0, 3000.0], 
    'zc': [228, 150, 164, 0, 0, 148, 86], 
    'steps': [0, 11, 0, 0, 0, 0, 0], 
    'actI': [0, 0, 0, 0, 0, 0, 0], 
    'T': [33.8125, 33.625, 33.9375, 34.125, 34.25, 34.1875, 34.25], 
    'sleep_f': [0, 1, 0, 5, 5, 4, 5], 
    'wearing': [1, 1, 1, 1, 1, 1, 1], 
    'chg': [0, 0, 0, 0, 0, 0, 0], 
    'lf_hf': [3.46, 0.0, 2.78, 2.38, 2.81, 0.0, 2.78],
    'ahi': [0, 0, 0, 0, 0, 0, 0],
    'ppg_config_0': [0, 0, 0, 0, 0, 0, 0],
    'respirate_rate': [0, 0, 0, 0, 0, 0, 0]
}
