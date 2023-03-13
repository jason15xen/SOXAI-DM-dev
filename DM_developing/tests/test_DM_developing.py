import pytest
from DM_developing import get_influx_db_feature

# Check csv data is properly processed to ML features.
def test_get_influx_db_feature():
  # Check the time range extracted.
  # From the day before 20:00:00(just time incloded) to the day 23:59:00(just time not included) is extracted.
  params = get_influx_db_feature("DM_developing/tests/csv/test_data.csv", ['2022-11-03'], 60)
  assert params == dict_boundary_check

  # No data extracted.
  params = get_influx_db_feature("DM_developing/tests/csv/test_data.csv", ['2022-10-16', '2022-10-17', '2022-10-18'], 60)
  assert params == dict_no_extracted

  # Feature param hv not in csv file.
  with pytest.raises(KeyError):
    get_influx_db_feature("DM_developing/tests/csv/test_data_no_zc_field.csv", ['2022-10-16'], 60)

# Result dicts.
dict_boundary_check = {
  '2022-11-03': {
    'time': ['2022-11-02T20:00:00+01:00', '2022-11-03T01:00:00+01:00', '2022-11-03T23:58:59+01:00'], 'hr': [56.0, 56.0, 0.0], 'hrv': [39.0, 49.0, 0.0], 'r': [0.73, 0.87, 0.0], 'dc': [11000.0, 10000.0, 2000.0], 'zc': [90, 0, 0], 'steps': [0, 0, 0], 'actI': [0, 0, 0], 'T': [35.4375, 35.1875, 35.5625], 'sleep_f': [5, 4, 5], 'wearing': [1, 1, 1], 'chg': [0, 0, 0], 'lf_hf': [0.0, 0.0, 0.0]
  }
}

dict_no_extracted = {
  '2022-10-16': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': []
  },
  '2022-10-17': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': []
  },
  '2022-10-18': {
    'time': [], 'hr': [], 'hrv': [], 'r': [], 'dc': [], 'zc': [], 'steps': [], 'actI': [], 'T': [], 'sleep_f': [], 'wearing': [], 'chg': [], 'lf_hf': []
  },
}
