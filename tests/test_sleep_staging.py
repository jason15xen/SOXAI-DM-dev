import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import re
import json
import pytest
import numpy as np
import pandas as pd
from SOXAI_SDK import SleepModel, TimeFilterFeatures, FeaturesProcess

def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)

def compare_results(expected_results, actual_results):
    """Compare expected vs actual results."""
    
    # (1) Compare keys
    expected_keys = set(expected_results.keys())
    actual_keys = set(actual_results.keys())

    missing_in_actual = expected_keys - actual_keys
    unexpected_in_actual = actual_keys - expected_keys

    assert expected_keys == actual_keys, (
            f"Key mismatch:\n"
            f"  Missing in actual: {missing_in_actual}\n"
            f"  Unexpected in actual: {unexpected_in_actual}"
            )
    
    # (2) Compare values
    float_tol=1e-3
    
    # FeaturesProcess
    compare_dicts(expected_results['FeaturesProcess'], 
                  actual_results['FeaturesProcess'],
                  float_tol)
    
    # TimeFilterFeatures
    compare_dicts(expected_results['TimeFilterFeatures'], 
                  actual_results['TimeFilterFeatures'],
                  float_tol)
    
    # SleepDailyDetail
    compare_dicts(expected_results['SleepDailyDetail'], 
                  actual_results['SleepDailyDetail'],
                  float_tol)
    
    # SleepNap
    assert len(expected_results['SleepNap']) == len(actual_results['SleepNap']), f"Mismatch in nap number: {abs(len(actual_results['SleepNap']) - len(expected_results['SleepNap']))} naps difference"
    for nap_num in range(len(expected_results['SleepNap'])):
        compare_dicts(expected_results['SleepNap'][nap_num], 
                      actual_results['SleepNap'][nap_num], 
                      float_tol)
    
    # SleepFeatures (latency, max_ahi, sleep_cluster, and spo2_data_list)
    assert expected_results['SleepFeatures'].keys() == actual_results['SleepFeatures'].keys()
    assert abs(actual_results['SleepFeatures']['latency'] - expected_results['SleepFeatures']['latency']) <= float_tol, f"Expected latency of {expected_results['SleepFeatures']['latency']} minutes, but received {actual_results['SleepFeatures']['latency']} minutes."
    assert abs(actual_results['SleepFeatures']['max_ahi'] - expected_results['SleepFeatures']['max_ahi']) <= float_tol, f"Expected AHI of {expected_results['SleepFeatures']['max_ahi']}, but received {actual_results['SleepFeatures']['max_ahi']}."
    for i in range(len(expected_results['SleepFeatures']['sleep_cluster'])):
        assert expected_results['SleepFeatures']['sleep_cluster'][i][0] == actual_results['SleepFeatures']['sleep_cluster'][i][0],  f"Expected sleep cluster to start at index {expected_results['SleepFeatures']['sleep_cluster'][i][0]}, but started at {actual_results['SleepFeatures']['sleep_cluster'][i][0]} instead."
        assert expected_results['SleepFeatures']['sleep_cluster'][i][1] == actual_results['SleepFeatures']['sleep_cluster'][i][1],  f"Expected sleep cluster to end at index {expected_results['SleepFeatures']['sleep_cluster'][i][1]}, but ended at {actual_results['SleepFeatures']['sleep_cluster'][i][1]} instead."
        assert expected_results['SleepFeatures']['sleep_cluster'][i][2] == actual_results['SleepFeatures']['sleep_cluster'][i][2],  f"Expected sleep cluster to last {expected_results['SleepFeatures']['sleep_cluster'][i][2]}, but lasted {actual_results['SleepFeatures']['sleep_cluster'][i][2]} instead."
        
    compare_lists(expected_results['SleepFeatures']['spo2_data_list'], actual_results['SleepFeatures']['spo2_data_list'], float_tol)
    
    print("✅ All values match within tolerance!")
    
def is_missing(val):
    """Evaluate None and NaN as same."""
    return val is None or (isinstance(val, float) and np.isnan(val))

def compare_lists(list1, list2, float_tol=1e-5):
    """Compare all items in two lists."""
    if len(list1) != len(list2):
        raise AssertionError(f"List lengths differ: {len(list1)} != {len(list2)}")

    for i, (v1, v2) in enumerate(zip(list1, list2)):
        if is_missing(v1) and is_missing(v2):
            continue  # treat None and np.nan as equal

        # Compare numeric (int, float, np.*) using np.isclose
        if isinstance(v1, (int, float, np.integer, np.floating)) and isinstance(v2, (int, float, np.integer, np.floating)):
            if not np.isclose(v1, v2, atol=float_tol, rtol=0):
                raise AssertionError(f"Numeric mismatch at index {i}: {v1} != {v2} (tol={float_tol})")
            continue

        # For non-numeric: strict equality
        if v1 != v2:
            raise AssertionError(f"Mismatch at index {i}: {v1} != {v2}")
            
def compare_dicts(expected, actual, float_tol=1e-5):
    """Compare all keys and values in two dictionaries."""
    assert expected.keys() == actual.keys(), "Dictionaries do not have the same keys."
    
    for key in expected:
        v1 = expected[key]
        v2 = actual[key]
        
        # Handle special case for 'time'
        if key == 'time':
            try:
                # Handle both scalar and list
                pd.to_datetime(v1)
                pd.to_datetime(v2)
            except Exception as e:
                raise AssertionError(f"Values under key 'time' are not all convertible to timestamps: {e}")
            continue  # skip value comparison
        
        # If both are lists, do element-wise comparison
        if isinstance(v1, list) and isinstance(v2, list):
            compare_lists(v1, v2, float_tol)
 
        # If neither are lists, compare directly
        elif not isinstance(v1, list) and not isinstance(v2, list):
            if is_missing(v1) and is_missing(v2):
                continue
            elif isinstance(v1, (int, float, np.integer, np.floating)) and isinstance(v2, (int, float, np.integer, np.floating)):
                if not np.isclose(v1, v2, atol=float_tol, rtol=0):
                    raise AssertionError(
                        f"Numeric mismatch at key '{key}': {v1} != {v2} (tol={float_tol})"
                    )
            else:
                if v1 != v2:
                    raise AssertionError(
                        f"Mismatch at key '{key}': {v1} != {v2}"
                    )
        else:
            # Mismatched types (e.g. list vs scalar)
            raise TypeError(
                f"Type mismatch at key '{key}': one is a list, the other is not"
            )
            
# test_case_folders = sorted(
#     [
#         os.path.join(r"tests/json/sleep_staging", f)
#         for f in os.listdir("tests/json/sleep_staging")
#         if f.startswith("test_case_")
#     ]
# )

# @pytest.mark.parametrize("test_case_folder", test_case_folders)
def test_sleep_staging(test_case_folder):
    """Run tests for all test cases inside tests/json/sleep_staging/"""
   
    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)", test_case_folder)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_folder}")
    
    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    csv_folder = f"{current_dir}/csv/sleep_staging/test_case_{case_num}/"
    
    # Construct file paths
    df_raw_path = os.path.join(csv_folder, "df_raw.csv")
    FeaturesProcess_path = os.path.join(test_case_folder, 'FeaturesProcess.json')
    TimeFilterFeatures_path = os.path.join(test_case_folder, 'TimeFilterFeatures.json')
    SleepDailyDetail_path = os.path.join(test_case_folder, 'SleepDailyDetail.json')
    SleepNap_path = os.path.join(test_case_folder, 'SleepNap.json')
    SleepFeatures_path = os.path.join(test_case_folder, 'SleepFeatures.json')
    
    # Ensure required CSV files exist before proceeding
    for file_path in [df_raw_path, FeaturesProcess_path, 
                      TimeFilterFeatures_path, SleepDailyDetail_path,
                      SleepNap_path, SleepFeatures_path]:
        assert os.path.exists(file_path), f"Missing required CSV file: {file_path}"
    
    # Load JSON test case
    FeaturesProcess_ = load_json(FeaturesProcess_path)
    TimeFilterFeatures_ = load_json(TimeFilterFeatures_path)
    SleepDailyDetail_ = load_json(SleepDailyDetail_path)
    SleepNap_ = load_json(SleepNap_path)
    SleepFeatures_ = load_json(SleepFeatures_path)
    
    expected_results = {'FeaturesProcess': FeaturesProcess_,
                        'TimeFilterFeatures': TimeFilterFeatures_,
                        'SleepDailyDetail': SleepDailyDetail_,
                        'SleepNap': SleepNap_,
                        'SleepFeatures': SleepFeatures_,
                        }
    
    # Load CSV file
    df_raw = pd.read_csv(df_raw_path)
    ring_data_dict = df_raw.to_dict(orient='list') # convert to dict
    
    # Test models
    actual_results = {}
    
    # Get FeaturesProcess results
    process = FeaturesProcess(interval_time=5)
    processed_dict = process.fit_transform(ring_data_dict)
    actual_results['FeaturesProcess'] = processed_dict
    
    # Get TimeFilterFeatures results
    time_filter_sleep = TimeFilterFeatures('sleep')
    filtered_dict = time_filter_sleep.fit_transform(processed_dict)
    actual_results['TimeFilterFeatures'] = filtered_dict
    
    # Get sleep results
    sleep = SleepModel(sleep_latency=10, interval_time=5)
    result_dict = sleep.calc_daily_detail(filtered_dict)
    actual_results['SleepDailyDetail'] = result_dict['daily_detail']
    actual_results['SleepNap'] = result_dict['nap_data']
    actual_results['SleepFeatures'] = {k: result_dict[k] for k in ['latency', 'max_ahi', 'sleep_cluster', 'spo2_data_list'] if k in result_dict}
    
   # Compare the results
    print("Running---------------------------------")
    compare_results(expected_results, actual_results)
    print("Passed---------------------------------")

# if __name__ == "__main__":
#     pytest.main()
    # for test_case_folder in test_case_folders:
    #     test_sleep_staging(test_case_folder)   