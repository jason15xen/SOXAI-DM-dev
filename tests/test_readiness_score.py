import json
import os
import re
import pandas as pd
import pytest
import numpy as np
from datetime import timedelta
from SOXAI_SDK.readiness_model import (  # Importing the readiness score functions
    RHR_score_fn, 
    get_score, 
    recovery_score_fn, 
    sleep_score_fn, 
    sleep_balance_fn,
    regularity_fn, 
    activity_score_fn, 
    balance_score_fn, 
    predict_readiness_today
    )

def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)


def compare_results(expected, actual, tolerance=0.1):
    """Compare expected vs actual results with a tolerance threshold."""
    
    numeric_keys = ['activity', 'balance', 'hrv','readiness','rec',
                    'reg', 'rhr', 'sleep', 'sleep balance', 'temp']
    non_numeric_keys = ['day']
    
    # Ensure both lists have the same length
    assert len(expected) == len(
        actual
    ), f"Mismatch in list lengths: Expected {len(expected)}, got {len(actual)}"

    for i, (exp_dict, act_dict) in enumerate(zip(expected, actual)):
        for key in exp_dict:
            assert (
                key in act_dict
            ), f"Key {key} is missing in actual results at index {i}"
            
        for key in numeric_keys:
            
            assert (
                key in act_dict
            ), f"Key {key} is missing in actual results at index {i}"
            
            assert isinstance(
                act_dict[key], (int, float)
            ), f"Value for {key} at index {i} is not numeric: {act_dict[key]}"

            # Check if values are within the allowed tolerance
            assert (
                abs(exp_dict[key] - act_dict[key]) <= tolerance
            ), f"Mismatch in {key} at index {i}: Expected {exp_dict[key]}, got {act_dict[key]}"
            
        for key in non_numeric_keys:
            assert (
                key in act_dict
            ), f"Key {key} is missing in actual results at index {i}"
            assert is_convertible_to_timestamp(act_dict[key]
                ), f"Key {key} is not a timestamp index {i}"
            
    print("✅ All values match within tolerance!")

def compare_predictions(expected, actual, tolerance=0.1):
    
    assert isinstance(
        actual, (int, float)
    ), "Value is not numeric"

    assert (
        abs(expected - actual) <= tolerance
        ), f"Expected {expected}, got {actual}"
    print("✅ All values match within tolerance!")
    
def is_convertible_to_timestamp(value):
    try:
        pd.to_datetime(value)
        return True
    except (ValueError, TypeError):
        return False
    
# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join(r"tests/json/readiness_score", f)
        for f in os.listdir("tests/json/readiness_score")
        if f.startswith("test_case_") and f.endswith(".json")
    ]
)

def utc_offset(df: pd.DataFrame):
    '''Convert to local time based on utc value.'''
    df['_time'] = pd.to_datetime( df['_time'], format='%Y-%m-%d %H:%M:%S%z')
    
    df['utc_offset_mins'] = pd.to_timedelta(df['utc_offset_mins'], unit='m')
    df['_time'] = pd.to_datetime(df['_time']) + df['utc_offset_mins']
    
    df = df.drop(['utc_offset_mins'], axis = 1)
    
    return df

def today_df_fn(df_dd: pd.DataFrame, wakeup_today: pd.Timestamp, bedtime_today: pd.Timestamp) :
    '''Get today's daily detail df using today's bedtime
        and wakeup time'''
    
    df_today = df_dd[df_dd['_time'] >= bedtime_today]
    df_today = df_today[df_today['_time'] <= wakeup_today].reset_index(drop = True)
    return df_today

@pytest.mark.parametrize("test_case_file", test_case_files)
def test_readiness_score(test_case_file):
    """Run tests for all JSON test cases inside tests/json/readiness_score/"""

    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")

    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    
    csv_folder = f"{current_dir}/csv/readiness_score/test_case_{case_num}/"

    # Construct CSV file paths
    daily_df_14days_path = os.path.join(csv_folder, "df14.csv")
    daily_df_30days_path = os.path.join(csv_folder, "df30.csv")
    daily_df_today_path = os.path.join(csv_folder, "dftoday.csv")
    df_dd_path = os.path.join(csv_folder, 'dailydetail.csv')

    # Ensure required CSV files exist before proceeding
    for file_path in [daily_df_14days_path, daily_df_30days_path, daily_df_today_path, df_dd_path]:
        assert os.path.exists(file_path), f"Missing required CSV file: {file_path}"

    # Load JSON test case
    test_case = load_json(test_case_file)

    description = test_case["description"]
    input_data = test_case["input"]
    expected_results = test_case["expected_results"]
    expected_prediction = test_case['next_day_prediction']['readiness']

    # Load CSV files
    daily_df_14days = pd.read_csv(daily_df_14days_path)
    daily_df_14days["_time"] = pd.to_datetime(daily_df_14days["_time"])

    daily_df_30days = pd.read_csv(daily_df_30days_path)
    daily_df_30days["_time"] = pd.to_datetime(daily_df_30days["_time"])

    daily_df_today = pd.read_csv(daily_df_today_path)
    daily_df_today["_time"] = pd.to_datetime(daily_df_today["_time"])
    
    # For testing, only evaluate days with data
    daily_df_14days = daily_df_14days[pd.to_datetime(daily_df_14days['_time'], utc=True).isin(daily_df_today['_time'])]
    daily_df_30days = daily_df_30days[pd.to_datetime(daily_df_30days['_time'], utc=True).isin(daily_df_today['_time'])]
    
    df_dd = pd.read_csv(df_dd_path, header=0)
    df_dd['_time'] = pd.to_datetime( df_dd['_time'], format='%Y-%m-%d %H:%M:%S%z')
    columns_to_keep = ['_time', 'health_hr_mean','utc_offset_mins']
    df_dd = df_dd[columns_to_keep]
    df_dd = utc_offset(df_dd)
    
    # Extract parameters from JSON
    step_goal = input_data['step_goal']
    cal_goal =  input_data['cal_goal']
    target_sleep =  input_data['target_sleep']
    north_latitude, east_longitude = input_data["location"]

    assert len(daily_df_14days) == len(daily_df_30days) == len(daily_df_today), 'Wrong length'

    # Compute Readiness Score Components
    # To replicate the actual query process, 
    # one day is evaluated at a time when multiple days of data are present
    final_scores = []
    for row in range(len(daily_df_14days)) :
        today = daily_df_today['_time'].iloc[row]
        
        # (1) RHR contributor
        RHR_avg = daily_df_30days['weighted_mean_sleep_hr_mean'].iloc[row]
        RHR_std = daily_df_30days['weighted_std_sleep_hr_mean'].iloc[row]
        RHR_last = daily_df_today['sleep_hr_mean'].iloc[row]
        RHR_score = RHR_score_fn(RHR_avg, RHR_last, RHR_std)

        # (2) HRV Balance Contributor
        HRV_avg = daily_df_30days['weighted_mean_sleep_hrv_mean'].iloc[row]
        HRV_std = daily_df_30days['weighted_std_sleep_hrv_mean'].iloc[row]
        HRV_last = daily_df_14days['weighted_mean_sleep_hrv_mean'].iloc[row]
        HRV_score = get_score(HRV_last, HRV_avg, HRV_std)

        # (3) Temperature Contributor
        temp_avg = daily_df_30days['weighted_mean_health_temperature_min'].iloc[row]
        temp_last = daily_df_today['health_temperature_min'].iloc[row]
        temp_score = get_score(temp_last, temp_avg, 2.0) # 2.0 degree deviation
        
        # (4) Recovery Contributor
        wakeup_today = (pd.to_datetime(daily_df_today['_time'].iloc[row]) + timedelta(minutes = int(daily_df_today['sleep_end_time_offset_mins'].iloc[row]  ))  )
        bedtime_today = (pd.to_datetime(daily_df_today['_time'].iloc[row]) + timedelta(minutes = int( daily_df_today['sleep_start_time_offset_mins'].iloc[row])))
        df_last = today_df_fn(df_dd, wakeup_today, bedtime_today)
        recovery_score = recovery_score_fn(df_last)
        
        # (5) Sleep Contributor
        sleep_avg = daily_df_30days['weighted_mean_sleep_total_time_true'].iloc[row]
        sleep_std = daily_df_30days['weighted_std_sleep_total_time_true'].iloc[row]
        nap_last = daily_df_today['sleep_nap_time'].iloc[row]
        sleep_last = daily_df_today['sleep_total_time_true'].iloc[row] 
        sleep_score = sleep_score_fn(sleep_avg, sleep_std,sleep_last, nap_last)
        
        # (6) Sleep Balance Contributor
        sleep_avg = daily_df_14days['weighted_mean_sleep_total_time_true'].iloc[row]
        sleep_balance_score = sleep_balance_fn(sleep_avg, target_sleep = target_sleep)
        
        # (7) Sleep Regularity Score
        bedtime_avg = daily_df_14days['mean_sleep_start_time_offset_mins'].iloc[row]
        wakeup_avg = daily_df_14days['mean_sleep_end_time_offset_mins'].iloc[row]
        bedtime_last = daily_df_today['sleep_start_time_offset_mins'].iloc[row]
        wakeup_last = daily_df_today['sleep_end_time_offset_mins' ].iloc[row]
        regularity_score = regularity_fn(bedtime_avg, wakeup_avg, bedtime_last, wakeup_last)
        
        # (8) Previous Day Activity Contributor
        steps_last = daily_df_today['activity_steps'].iloc[row]
        cals_last = daily_df_today['activity_calories'].iloc[row]
        steps_avg = daily_df_30days['mean_activity_steps'].iloc[row]
        cals_avg = daily_df_30days['mean_activity_calories'].iloc[row]
        activity_score = activity_score_fn(steps_last, cals_last,
                         steps_avg, cals_avg,
                               step_goal, cal_goal)
        
        # (9) Activity Balance Contributor
        fortnight_steps_avg = daily_df_14days['mean_activity_steps'].iloc[row]
        fortnight_cals_avg = daily_df_14days['mean_activity_calories'].iloc[row]
        fortnight_cal_intensity = daily_df_14days['cal_record'].iloc[row]
        balance_score = balance_score_fn(fortnight_steps_avg, fortnight_cals_avg,steps_avg, cals_avg, fortnight_cal_intensity, step_goal, cal_goal)

        # Readiness Score
        readiness_score =  np.nanmean([i for i in [RHR_score, HRV_score, temp_score, recovery_score, sleep_score, 
                                       sleep_balance_score, regularity_score, activity_score, balance_score] if i!= 0])
        
        # Format Readiness Score
        total_scores = [{
                        'activity': activity_score,
                        'balance': balance_score,
                        'day': str(today),
                        'hrv': HRV_score,
                        'readiness': readiness_score,
                        'rec': recovery_score,
                        'reg': regularity_score,
                        'rhr': RHR_score,
                        'sleep': sleep_score,
                        'sleep balance': sleep_balance_score,
                        'temp': temp_score
            }]
        
        final_scores += total_scores
    
    # Prepare actual results for comparison
    actual_results = [
        {k: v for k, v in record.items() if k not in ["_time", "uid"]}
        for record in final_scores
    ]
    
    print(actual_results)
    # Compare the results
    print(f"Running: {description}")
    compare_results(expected_results, actual_results)
    
    df_score = pd.DataFrame(final_scores)
    df_score['day'] = pd.to_datetime(df_score['day'])
    actual_prediction = predict_readiness_today(df_score, north_latitude, east_longitude)

    compare_predictions(expected_prediction, actual_prediction)
    print(f"{description} passed!")

        

if __name__ == "__main__":
    pytest.main()
    # for test_case_file in test_case_files:
    #     test_readiness_score(test_case_file)