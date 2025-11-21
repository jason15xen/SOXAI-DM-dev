import json
import sys
sys.path.append('DM_dev')
from SOXAI_SDK import common

import numpy as np
import pandas as pd

"""
This file is for debugging data processing.
It reads configuration from 'debug_config_1min.json' and processes data accordingly.
This file can be deleted after debugging is complete.
"""

INPUT_CONFIG_FILE = [
    # "debug_config_1min_2days.json",
    # "debug_config_1min_leading_zeros.json",
    # "debug_config_1min_no_interpolate.json",
    # "debug_config_1min_with_interpolate.json",
    # "debug_config_5min_daytime_no_interpolate.json",
    # "debug_config_5min_leading_zeros.json",
    # "debug_config_5min_no_interpolate.json",
    # "debug_config_5min_with_interpolate.json",
    # "debug_config_5min_with_sleep_seq.json",
    # "debug_config_activity_model_5min_no_interpolate.json",
    # "debug_config_feature_model_5min_no_interpolate.json",
    # "debug_config_health_model_5min_no_interpolate.json",
    # "debug_config_sleep_model_5min_no_interpolate.json",
    # "issue_data.json",
    "test_1.json"
]

input_interval_time = 5
process_type = 'sleep'

def execute_data_process(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)

    # ring_data_dict内の "nan" 文字列を np.nan に置換
    for key, value_list in config['ring_data_dict'].items():
        # リスト内の各要素をチェックし、"nan" であれば np.nan に、そうでなければ元の値を使用
        new_list = [np.nan if item == "nan" else item for item in value_list]
        config['ring_data_dict'][key] = new_list

    result = common.data_process(
        ring_data_dict=config['ring_data_dict'],
        process_type=process_type,
        user_info=config['user_info'],
        is_activity_category=True if process_type == 'activity' else False,
        query_day=config['query_day'],
        interval_time=input_interval_time
    )
    return result

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.strftime("%Y-%m-%d %H:%M:%S%z")
        elif isinstance(obj, np.datetime64):
            return pd.Timestamp(obj).strftime("%Y-%m-%d %H:%M:%S%z")
        return super(NumpyEncoder, self).default(obj)

# 設定ファイルの読み込み
def main():
    interval_time = input_interval_time
    for config_path in INPUT_CONFIG_FILE:
        file_name = config_path.replace(".json", "")
        result = execute_data_process("resources/fixtures/" + config_path)
        
        if process_type == 'feature':
            result["detail"]["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in result["detail"]["time"]]
            result_df = pd.DataFrame(result["detail"])
            result_df.to_csv(f"resources/result/feature/{str(interval_time)}/{file_name}.csv", index=False)
        
        if process_type in ['health', 'activity', 'sleep']:
            result["detail"]["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in result["detail"]["time"]]
            file_name = config_path.replace(".json", "")
            result_df = pd.DataFrame(result["detail"])
            result_df.to_csv(f"resources/result/detail/{str(interval_time)}/{file_name}.csv", index=False)
            daily_data = result["daily_info"]
            with open(f"resources/result/daily/{str(interval_time)}/{file_name}.json", 'w') as f:
                json.dump(daily_data, f, cls=NumpyEncoder, indent=4)
        
        if process_type == 'activity' and result.get("activity_category") is not None:
            daily_data = result["activity_category"]
            with open(f"resources/result/category/{str(interval_time)}/debug_output_activity_{file_name}.json", 'w') as f:
                json.dump(daily_data, f, cls=NumpyEncoder, indent=4)
    print("done")

if __name__ == "__main__":
    main()