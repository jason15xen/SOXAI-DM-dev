import os
import re
import json
import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from SOXAI_SDK import process_features_oxygen_saturation, apply_ML_SpO2

def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)

def compare_results(expected_results: dict, actual_results: dict, tolerance: float = 0.01):
    """Compare expected vs actual results with a tolerance threshold."""
    
    assert expected_results.keys() == actual_results.keys(), (
        f"Key mismatch:\nExpected keys: {set(expected_results.keys())}\n"
        f"Actual keys: {set(actual_results.keys())}"
    )

    for key in expected_results:
        expected = expected_results[key]
        actual = actual_results[key]

        if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
            try:
                assert len(expected) == len(actual), f"Length mismatch: {len(expected)} != {len(actual)}"
                for i, (exp, act) in enumerate(zip(expected, actual)):
                    assert abs(exp - act) <= tolerance, (
                        f"Mismatch at index {i}: Expected {exp}, got {act}, "
                        f"difference = {abs(exp - act)} > tolerance = {tolerance}"
                    )
                    
            except AssertionError as e:
                raise AssertionError(f"Mismatch in list at key '{key}': {e}")
        
        elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            assert abs(expected - actual) <= tolerance, (
                f"Mismatch in value at key '{key}': Expected {expected}, got {actual}, "
                f"difference = {abs(expected - actual)} > tolerance = {tolerance}"
            )
        
        else:
            assert expected == actual, (
                f"Mismatch in value at key '{key}': Expected {expected}, got {actual}"
            )
    
    print("✅ All values match within tolerance!")

# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join(r"tests/json/oxygen_saturation", f)
        for f in os.listdir("tests/json/oxygen_saturation")
        if f.startswith("test_case_") and f.endswith(".json")
    ]
)

@pytest.mark.parametrize("test_case_file", test_case_files)
def test_oxygen_saturation(test_case_file):
    """Run tests for all JSON test cases inside tests/json/oxygen_saturation/"""

    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")
        
    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    
    csv_folder = f"{current_dir}/csv/oxygen_saturation/test_case_{case_num}/"
    
    # Construct CSV file paths
    path_acdc = os.path.join(csv_folder, "df_acdc.csv")
    
    # Ensure required CSV files exist before proceeding
    assert os.path.exists(path_acdc), f"Missing required CSV file: {path_acdc}"
    
    # Load JSON test case
    test_case = load_json(test_case_file)
    description = test_case["description"]
    lower_lim = test_case['lower_lim']
    expected_results = {'SpO2' : test_case["expected_results"],
                      'MAE': test_case['MAE'],
                      'RMSE':  test_case['RMSE']}
    
    # Load CSV files
    df_acdc = pd.read_csv(path_acdc)
    df_acdc = df_acdc[df_acdc['SpO2'] >= lower_lim]
    y_truth = df_acdc['SpO2']
    
    # Preprocess
    normalization = True
    df_acdc = process_features_oxygen_saturation(df_acdc, lower_lim, normalization) 
    
    # Apply ML model
    actual_results = {}
    model_name = 'mlp' # 'lin
    actual_results['SpO2'] = apply_ML_SpO2(df_acdc, lower_lim, model_name, normalization)
    actual_results['MAE'] = mean_absolute_error(actual_results['SpO2'], y_truth)
    actual_results['RMSE'] = np.sqrt(mean_squared_error(actual_results['SpO2'], y_truth))
    
    print(f"Running: {description}")
    compare_results(expected_results, actual_results)
    print(f"{description} passed!")
    
if __name__ == "__main__":
    pytest.main()
    # for test_case_file in test_case_files:
    #     test_oxygen_saturation(test_case_file)   