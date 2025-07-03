import json
import os
import re
import pandas as pd
import pytest
from SOXAI_SDK import (  # Importing the recommended sleep time function
    get_recommended_sleep
    )


def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)


def compare_results(expected, actual, tolerance=1):
    """Compare expected vs actual results with a tolerance threshold."""
    
    # Ensure both lists have the same length
    assert len(expected) == len(
        actual
    ), f"Mismatch in list lengths: Expected {len(expected)}, got {len(actual)}"

    for i, (exp_dict, act_dict) in enumerate(zip(expected, actual)):
        
        key_int = 'recommended_sleeptime'
        assert isinstance(act_dict[key_int],  (int, float)), f"Value for {key_int} at index {i} is not numeric: {act_dict[key_int]}"
        
        # Check if values are within the allowed tolerance
        assert (
            abs(exp_dict[key_int] - act_dict[key_int]) <= tolerance
        ), f"Mismatch in {key_int} at index {i}: Expected {exp_dict[key_int]}, got {act_dict[key_int]}"
        
        for key in exp_dict:
            assert (
                key in act_dict
            ), f"Key {key} is missing in actual results at index {i}"
        
        def _is_convertible_to_timestamp(value):
            try:
                pd.to_datetime(value)
                return True
            except (ValueError, TypeError):
                return False
        
        keys_timestamps = ['recommended_bedtime', 'recommended_wakeup_early', 'recommended_wakeup_late']
        for key in keys_timestamps:
            assert exp_dict[key] == act_dict[key], f"Mismatch in {key} at index {i}: Expected {exp_dict[key]}, got {act_dict[key]}"
            assert _is_convertible_to_timestamp(act_dict[key]), \
                f"Value for {key} at index {i} is not convertible to a timestamp: {act_dict[key]}"
    
    print("✅ All values match!")


# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join(r"tests/json/sleep_recommend_bedtime", f)
        for f in os.listdir("tests/json/sleep_recommend_bedtime")
        if f.startswith("test_case_") and f.endswith(".json")
    ]
)

@pytest.mark.parametrize("test_case_file", test_case_files)
def test_recommended_bedtime_score(test_case_file):
    """Run tests for all JSON test cases inside tests/json/sleep_recommend_bedtime/"""

    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")

    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    csv_folder = f"{current_dir}/csv/sleep_recommend_bedtime/test_case_{case_num}/"
    # current_dir = os.getcwd() 
    # csv_folder = f"{current_dir}/tests/csv/sleep_recommend_bedtime/test_case_{case_num}/"

    # Construct CSV file paths
    df_csv_path = os.path.join(csv_folder, "daily_data.csv")

    # Ensure required CSV files exist before proceeding
    for file_path in [df_csv_path]:
        assert os.path.exists(file_path), f"Missing required CSV file: {file_path}"

    # Load JSON test case
    test_case = load_json(test_case_file)

    description = test_case["description"]
    input_data = test_case["input"]
    expected_results = test_case["expected_results"]

    # Load CSV files
    df = pd.read_csv(df_csv_path)
    df["_time"] = pd.to_datetime(df["_time"])
    
    # Extract parameters from JSON
    age = input_data["age"]
    location = input_data["location"]
    north_latitude, east_longitude = location
    # Compute Recommended Bedtime, Sleep Time, and wakeup times
    actual_results = get_recommended_sleep(df, age, north_latitude, east_longitude)
    actual_results = [actual_results]
    
    print(actual_results)
    # Compare the results
    
    print(f"Running: {description}")
    compare_results(expected_results, actual_results)
    print(f"{description} passed!")


if __name__ == "__main__":
    pytest.main()
    
    # for test_case_file in test_case_files:
    #     test_recommended_bedtime_score(test_case_file)