import json
import os
import re
import pandas as pd
import pytest
import numpy as np
from SOXAI_SDK import (  # Importing the sleep score functions
    sleep_duration_score,
    sleep_efficiency_score,
    sleep_latency_score,
    sleep_timing_score,
    alert_score,
    breathing_score,
    nwaso_fn,
    sleep_score_fn,
    )


def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)


def compare_results(expected, actual, tolerance=0.1):
    """Compare expected vs actual results with a tolerance threshold."""

    # Ensure both lists have the same length
    assert len(expected) == len(
        actual
    ), f"Mismatch in list lengths: Expected {len(expected)}, got {len(actual)}"

    for i, (exp_dict, act_dict) in enumerate(zip(expected, actual)):
        for key in exp_dict:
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

    print("✅ All values match within tolerance!")


# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join(r"tests/json/sleep_score", f)
        for f in os.listdir("tests/json/sleep_score")
        if f.startswith("test_case_") and f.endswith(".json")
    ]
)


@pytest.mark.parametrize("test_case_file", test_case_files)
def test_sleep_score(test_case_file):
    """Run tests for all JSON test cases inside tests/json/sleep_score/"""

    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")

    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    
    csv_folder = f"{current_dir}/csv/sleep_score/test_case_{case_num}/"

    # Construct CSV file paths
    df_csv_path = os.path.join(csv_folder, "daily_data.csv")
    detail_csv_path = os.path.join(csv_folder, "detail_data.csv")
    raw_csv_path = os.path.join(csv_folder, "raw_data.csv")

    # Ensure required CSV files exist before proceeding
    for file_path in [df_csv_path, detail_csv_path, raw_csv_path]:
        assert os.path.exists(file_path), f"Missing required CSV file: {file_path}"

    # Load JSON test case
    test_case = load_json(test_case_file)

    description = test_case["description"]
    input_data = test_case["input"]
    expected_results = test_case["expected_results"]

    # Load CSV files
    df = pd.read_csv(df_csv_path)
    df["_time"] = pd.to_datetime(df["_time"])

    df_dd = pd.read_csv(detail_csv_path)
    df_dd["_time"] = pd.to_datetime(df_dd["_time"])

    df_raw = pd.read_csv(raw_csv_path)
    df_raw["_time"] = pd.to_datetime(df_raw["_time"])
    
    # Adjust timezone offset 
    # Necessary for calculuations comparing df_raw with df_dd and df
    df_raw = df_raw.sort_values('_time')
    df_dd = df_dd.sort_values('_time')
    merged = pd.merge_asof(
        df_raw, df_dd[["_time", "utc_offset_mins"]], on="_time", direction="nearest")
    offsets = merged["utc_offset_mins"]
    df_raw["_time"] = df_raw["_time"] + pd.to_timedelta(offsets, "min")
    df_dd["_time"] = pd.to_datetime(df_dd["_time"]) + pd.to_timedelta(df_dd["utc_offset_mins"], "min")


    # Extract parameters from JSON
    age = input_data["age"]
    north_latitude, east_longitude = input_data["location"]

    # Compute Sleep Score Components
    # To replicate the actual query process, 
    # one day is evaluated at a time when multiple days of data are present
    final_scores = []
    for day in range(len(df)) :
        df_today = df.iloc[[day], :].reset_index(drop = True) 
        df_yest_today = df.iloc[max(0, day-1): day+1, :].reset_index(drop = True) 
        
        duration_scores = sleep_duration_score(df_today, age)
        efficiency_scores = sleep_efficiency_score(df_today)
        latency_scores = sleep_latency_score(df_today)
        timing_scores = sleep_timing_score(df_today, north_latitude, east_longitude)
        breathing_scores = breathing_score(df_today)
        
        # empty_df = pd.DataFrame(
        #     columns=df_yest_today.columns
        #     )  # Create empty DataFrame with same structure
        
        #alt_df = pd.concat([empty_df, df_yest_today], ignore_index=True)  # Append empty DataFrame at start
        try:
            alertness_scores = alert_score(df_dd, df_raw, df_yest_today)[-1:] # error
        except:
            alertness_scores = [np.nan]
            
        try:
            nwaso_scores = nwaso_fn(df_today, df_raw) # error
        except:
            nwaso_scores = [np.nan]
        
        # Compute Final Sleep Score
        _, total_scores = sleep_score_fn(
            df_today,
            "test_uid",
            duration_scores,
            efficiency_scores,
            latency_scores,
            timing_scores,
            alertness_scores,
            breathing_scores,
            nwaso_scores,
        )
        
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
    print(f"{description} passed!")


if __name__ == "__main__":
    pytest.main()
    # for test_case_file in test_case_files:
    #     test_sleep_score(test_case_file)