import math
import os

import pytest
from SOXAI_SDK import get_influx_db_feature

current_dir = os.path.dirname(__file__)
# Check csv data is properly processed to ML features.
def test_get_influx_db_feature():
  # Confirm extracted time range.
  # From the day before 20:00:00(just time incloded) to the day 23:59:00(just time not included) is extracted.
  params = get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-11-03'], 60)
  assert params == dict_time_boundary_check

  # Time Difference is changed, and extracted time range changes.
  params = get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-11-03'], 600)
  assert params == dict_time_difference_10h

  # Time is out of range.
  params = get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-10-16', '2022-10-17', '2022-10-18'], 60)
  assert params == dict_no_extracted

  # Time Difference boundary ok.
  get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-10-16'], 1439)

  # Max time difference is 24h.
  with pytest.raises(ValueError):
    get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-10-16'], 1440)

  with pytest.raises(ValueError):
    get_influx_db_feature(current_dir + "/csv/test_data.csv", ['2022-10-16'], -1440)

  # Feature param zc not in csv file - missing columns are filled with NaN.
  # 欠けているカラムはNaNで埋められる（KeyErrorは発生しない）
  params = get_influx_db_feature(current_dir + "/csv/test_data_no_zc_field.csv", ['2022-10-16'], 60)
  assert all(math.isnan(v) if isinstance(v, float) else False for v in params['2022-10-16']['zc'])

# Result dicts.
dict_time_boundary_check = {
  '2022-11-03': {
    'time': ['2022-11-02T20:00:00+01:00', '2022-11-03T01:00:00+01:00', '2022-11-03T23:58:59+01:00'], 'hr': [56.0, 56.0, 0.0], 'hrv': [39.0, 49.0, 0.0], 'r': [0.73, 0.87, 0.0], 'dc': [11000.0, 10000.0, 2000.0], 'zc': [90, 0, 0], 'steps': [0, 0, 0], 'actI': [0, 0, 0], 'T': [35.4375, 35.1875, 35.5625], 'sleep_f': [5, 4, 5], 'wearing': [1, 1, 1], 'chg': [0, 0, 0], 'lf_hf': [0.0, 0.0, 0.0], 'act_mlc': [101010101, 101010101, 101010101], 'respirate_rate': [0, 0, 0], 'ahi': [0, 0, 0], 'ppg_config_0': [0, 0, 0], 'sleep_seq': [0, 0, 0], 'FW_version': [1022, 1022, 1022]
  }
}

dict_time_difference_10h = {
  '2022-11-03': {
    'time': ['2022-11-03T04:59:59+10:00', '2022-11-03T05:00:00+10:00', '2022-11-03T10:00:00+10:00'], 'hr': [60.0, 56.0, 56.0], 'hrv': [52.0, 39.0, 49.0], 'r': [0.0, 0.73, 0.87], 'dc': [5000.0, 11000.0, 10000.0], 'zc': [8, 90, 0], 'steps': [0, 0, 0], 'actI': [0, 0, 0], 'T': [36.0625, 35.4375, 35.1875], 'sleep_f': [5, 5, 4], 'wearing': [1, 1, 1], 'chg': [0, 0, 0], 'lf_hf': [0.0, 0.0, 0.0], 'act_mlc': [101010101, 101010101, 101010101], 'respirate_rate': [0, 0, 0], 'ahi': [0, 0, 0], 'ppg_config_0': [0, 0, 0], 'sleep_seq': [0, 0, 0], 'FW_version': [1022, 1022, 1022]
  }
}

dict_no_extracted = {
  '2022-10-16': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': [], 'act_mlc': [], 'respirate_rate': [], 'ahi': [], 'ppg_config_0': [], 'sleep_seq': [],'FW_version': []
  },
  '2022-10-17': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': [], 'act_mlc': [], 'respirate_rate': [], 'ahi': [], 'ppg_config_0': [], 'sleep_seq': [],'FW_version': []
  },
  '2022-10-18': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': [], 'act_mlc': [], 'respirate_rate': [], 'ahi': [], 'ppg_config_0': [], 'sleep_seq': [],'FW_version': []
  },
}
