from SOXAI_SDK import temperature_probabilities, wakeup_temp, ovulation_process, TempValueError, get_ovulation_from_firebase
import pytest
import pandas as pd

all_same_temperature = [
    '1NA', '1NA', 36.1875, 36.1875, '1NA', '1NA', '1NA', 36.1875, '1NA', '1NA', 36.1875, '1NA'
]

# this error happens when one cycle's temperature are all same except 1NA.
def test_temperature_probabilities():
    with pytest.raises(TempValueError):
        temperature_probabilities(all_same_temperature, 5)

# this error happens when input menstrual period overlap.
def test_menstrual_period_overlap():
    with pytest.raises(ValueError):
        soxai_period_data = pd.DataFrame(pd.read_csv('tests/csv/test_menstrual_period_overlap.csv'))
        soxai_temp_data = pd.DataFrame(pd.read_csv('demo_data/sabrina_crepaldi_temp.csv'), columns=['_time','health_T','sleep_sleep','utc_offset_mins'])
        soxai_temp_data = soxai_temp_data.rename(columns={'health_T':'temperature'})
        soxai_wakeup_data = pd.DataFrame(pd.read_csv('demo_data/sabrina_crepaldi_wakeups.csv'))
        # predictions
        CSV_file,Temp_Matrixr = ovulation_process(soxai_period_data, soxai_temp_data, soxai_wakeup_data)
# Added
import re
import os
import json
import numpy as np

def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)


def compare_results(expected, actual, tolerance=0.001):
    """Compare expected vs actual results."""
    
    # Ensure both lists have the same length
    assert len(expected) == len(
        actual
        ), f"Mismatch in list lengths: Expected {len(expected)}, got {len(actual)}"
    
    
    def is_equal(val1, val2):
        import math
        if isinstance(val1, list) and isinstance(val2, list):
            # Ensure both lists have the same length
            if len(val1) != len(val2):
                return False
            # Compare each element of the lists
            return all(math.isnan(v1) and math.isnan(v2) or v1 == v2 for v1, v2 in zip(val1, val2))
        else:
            # Check if both are NaN or the same value
            return (math.isnan(val1) and math.isnan(val2)) or val1 == val2
        
    def _is_convertible_to_timestamp(value):
        if value is None:  # Allow None explicitly
            return True
        try:
            pd.to_datetime(value)
            return True
        except (ValueError, TypeError):
            return False
        
    key_numeric = ['average_cycle_length', 'confidence', 'cycle_length', 'cycle_number', 'period_flow', 'period_length', 'temperature_observed', 'uncertainty', 'uncovered_sequence']
    for idx in range(len(expected)):
        print('CYCLE ' + str(actual[idx]['cycle_number'][0]))
        
        for feature in expected[idx].keys():
            # Check if same values
            assert feature in actual[idx].keys(), f"Missing values for {feature}"
            assert len(expected[idx][feature]) == len(actual[idx][feature]), f"Mismatch in list lengths: Expected {len(expected[feature])}, got {len(actual[feature])}"
 
            if feature not in ['_time', 'confidence', 'uncertainty']:
                assert is_equal(expected[idx][feature], actual[idx][feature]), \
                    f"Mismatch in {feature}. Expected {expected[idx][feature]}, got {actual[idx][feature]}"
            if feature == '_time':
                assert expected[idx][feature] == actual[idx][feature], f"Mismatch in {feature}. Expected {expected[idx][feature]}, got {actual[idx][feature]}"
            if feature in ['confidence', 'uncertainty']:
                assert np.all( np.abs(np.array(expected[idx][feature]) - np.array(actual[idx][feature])) < tolerance), f"Mismatch in {feature}. Expected {expected[idx][feature]}, got {actual[idx][feature]}"
                
            # Ensure float or integers for numeric keys
            if feature in key_numeric:
                assert all(isinstance(actual[idx][feature][ix], (int, float)) for ix in range(len(actual))),  f"Value for {feature} at index {idx} is not numeric: {actual[feature][idx]}"
            
            if feature == 'confidence':
                if actual[idx][feature][0] >= 0.75 :
                    assert 5 in actual[idx]['uncovered_sequence'], f"Error in sequence for {feature}. Missing ovulation state"
                    assert max(actual[idx]['uncovered_sequence']) == 10, f"Error in sequence for {feature}. Missing end state."
                    assert min(actual[idx]['uncovered_sequence']) == 1, f"Error in sequence for {feature}. Missing start state."
                
             # Ensure that confidence is between 0 and 1
            if feature == 'confidence':
                for ix in range(len(actual[idx][feature])):
                    assert 0 <= actual[idx][feature][ix] <= 1,  f" Value for {feature} at index {idx} is not between 0 and 1: {actual[idx][feature]}"
    
            # Ensure that cycle length is positive
            if feature == 'cycle length':
                for ix in range(len(actual[idx][feature])):
                    assert 0 <= actual[idx][feature][ix],  f" Value for {feature} at index {idx} is not greater than 0: {actual[idx][feature]}"
    
            # Ensure that cycle validity is binary
            if feature == 'cycle validity':
                for ix in range(len(actual[idx][feature])):
                    assert 0 == actual[idx][feature][ix] or 1 == actual[idx][feature][ix],  f" Value for {feature} at index {idx} is not binary: {actual[idx][feature]}"
            
            # Ensure that ovulation date is a time or None
            if feature == 'ovulation date':
                for ix in range(len(actual[idx][feature])):
                    assert _is_convertible_to_timestamp(actual[idx][feature][ix]), \
                    f"Value for {feature} at index {idx} is not convertible to a timestamp: {actual[idx][feature]}"
            
            print(feature.upper() + " ✅")
            print('Expected:')
            print(expected[idx][feature])
            print('Actual:')
            print(actual[idx][feature])
            print('--------------------------------')  
    print("✅ All values match!")



# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join(r"tests/json/ovulation_model", f)
        for f in os.listdir("tests/json/ovulation_model")
        if f.startswith("test_case_") and f.endswith(".json")
    ]
)

@pytest.mark.parametrize("test_case_file", test_case_files)
def test_ovulation_pred(test_case_file):
    """Run tests for all JSON test cases inside tests/json/ovulation_model"""

    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")

    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__) # current_dir = os.getcwd() 
    csv_folder = f"{current_dir}/csv/ovulation_model/test_case_{case_num}/"
    
    # Construct CSV file paths
    df_csv_path = [os.path.join(csv_folder, file) for file in os.listdir(csv_folder)]

    # Ensure required CSV files exist before proceeding
    for file_path in df_csv_path:
        assert os.path.exists(file_path), f"Missing required CSV file: {file_path}"
    
    # Load JSON test case
    test_case = load_json(test_case_file)
    expected_results = test_case['results']
    uid = test_case["uid"]
    sync_date = test_case["sync_date"]
    input_cycle = test_case["cycle"]
    input_period = test_case["period"]
    period_dates = test_case["period_dates"]
    
    # Load CSV files
    soxai_temp_data = pd.read_csv(os.path.join(csv_folder, "daily_detail.csv"))
    soxai_wakeup_data = pd.read_csv(os.path.join(csv_folder, "daily_prod.csv"))
    soxai_temp_data["_time"] = pd.to_datetime(soxai_temp_data["_time"])
    soxai_wakeup_data["_time"] = pd.to_datetime(soxai_wakeup_data["_time"])
    
    actual_results = get_ovulation_from_firebase(uid, sync_date,
                                                 input_cycle,input_period,
                                                 period_dates,
                                                 soxai_temp_data, 
                                                 soxai_wakeup_data)
    
    for idx in range(len(actual_results)):
        actual_results[idx]['_time'] = [str(t) for t in actual_results[idx]['_time']]
    
    # Compare the results
    print(f"Running Test Case {case_num}")
    compare_results(expected_results, actual_results)
    print(f"Test Case {case_num} passed!")


if __name__ == "__main__":
    pytest.main()
    
    # for test_case_file in test_case_files:
    #     test_ovulation_pred(test_case_file)