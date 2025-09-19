import json
import sys
sys.path.append('DM_dev')
from SOXAI_SDK import common

"""
This file is for debugging data processing.
It reads configuration from 'debug_config_1min.json' and processes data accordingly.
This file can be deleted after debugging is complete.
"""

INPUT_CONFIG_FILE = "resources/fixtures/debug_config_5min_no_interpolate.json"

# 設定ファイルの読み込み
def main():
    with open(INPUT_CONFIG_FILE, 'r') as f:
        config = json.load(f)
    result = common.data_process(
        ring_data_dict=config['ring_data_dict'],
        process_type=config['process_type'],
        user_info=config['user_info'],
        is_activity_category=config['is_activity_category'],
        query_day=config['query_day']
    )
    print(result)

if __name__ == "__main__":
    main()
