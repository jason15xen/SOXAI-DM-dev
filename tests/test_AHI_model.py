import os
import re
import math
import json
import torch
import random
import pytest
import numpy as np
import pandas as pd
from SOXAI_SDK import run_AHI_LSTM

def load_json(file_path):
    """Load an individual test case from a JSON file."""
    with open(file_path, "r") as file:
        return json.load(file)

def compare_results(expected: int, actual: int):
    """Compare expected vs actual AHI class."""
    
    if isinstance(expected, np.generic):
        expected = expected.item()
    if isinstance(actual, np.generic):
        actual = actual.item()
    
    both_none = expected is None and actual is None
    both_nan = isinstance(expected, float) and isinstance(actual, float) and math.isnan(expected) and math.isnan(actual)
    both_ints_equal = int(expected) == int(actual) if isinstance(expected, (int, np.integer)) and isinstance(actual, (int, np.integer)) else False

    assert both_none or both_nan or both_ints_equal, f"Inputs not equal or invalid: expected class is {expected}, but actual class is {actual}."
    
    print("✅ All values match!")

def set_seed(seed: int = 42):
    '''
    Set random seed for reproducibility across PyTorch.
    
    Args:
        seed (int): The random seed value to use for all libraries.
    '''
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
# Get all test case JSON files dynamically
test_case_files = sorted(
    [
        os.path.join("tests/json/AHI_class", f)
        for f in os.listdir("tests/json/AHI_class")
        if f.startswith("test_case_") and f.endswith(".json")
    ],
    key=lambda x: int(re.search(r'test_case_(\d+)', os.path.basename(x)).group(1))
)

@pytest.mark.parametrize("test_case_file", test_case_files)
def test_AHI_class(test_case_file):
    """Run tests for all JSON test cases inside tests/json/AHI_class/"""
    
    # Extract test case number from JSON filename (e.g., test_case_1.json → 1)
    match = re.search(r"test_case_(\d+)\.json", test_case_file)
    if not match:
        pytest.skip(f"Skipping invalid test case file: {test_case_file}")
        
    case_num = match.group(1)  # Extract case number
    print('case_num:;', case_num)
    
    # Define CSV folder dynamically based on the extracted case number
    current_dir = os.path.dirname(__file__)
    csv_folder = f"{current_dir}/csv/AHI_class/"

    # Construct CSV file paths
    path_ahi = os.path.join(csv_folder, "test_case_" + str(case_num)+ ".csv")
    
    # Ensure required CSV files exist before proceeding
    assert os.path.exists(path_ahi), f"Missing required CSV file: {path_ahi}"
    
    # Load JSON test case
    test_case = load_json(test_case_file)
    expected_AHI_prediction = test_case["AHI_class_prediction"]
    
    # Load CSV file
    df_ahi = pd.read_csv(path_ahi)
    
    # Apply ML model
    set_seed(42)
    actual_AHI_prediction = run_AHI_LSTM(df_ahi)
      
    print(f"Running: test_case_{case_num}")
    compare_results(expected_AHI_prediction, actual_AHI_prediction)
    print(f"test_case_{case_num} passed!")
    
if __name__ == "__main__":
    pytest.main()
    # for test_case_file in test_case_files:
    #     test_AHI_class(test_case_file)   