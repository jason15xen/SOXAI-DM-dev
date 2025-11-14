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
    "issue_data.json"
]

input_interval_time = 1
process_type = 'activity'

def execute_data_process(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    result = common.data_process(
        ring_data_dict=config['ring_data_dict'],
        process_type=process_type,
        user_info=config['user_info'],
        is_activity_category=True if process_type == 'activity' else False,
        query_day=config['query_day'],
        is_interpolate=True,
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


def test_FeaturesProcess():
    from SOXAI_SDK.preprocessing import FeaturesProcess as new_FeaturesProcess
    from SOXAI_SDK.preprocessing_bk import FeaturesProcess as prev_FeaturesProcess
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline

    FeaturesProcess_CONFIG_FILE = [
        "resources/fixtures/debug_config_5min_no_interpolate.json",
        "resources/fixtures/debug_config_5min_with_interpolate.json",
        "resources/fixtures/debug_config_5min_daytime_no_interpolate.json",
    ]

    for i, config_path in enumerate(FeaturesProcess_CONFIG_FILE):
        with open(config_path, 'r') as f:
            config = json.load(f)

        prev_featuresprocess = prev_FeaturesProcess()
        new_featuresprocess = new_FeaturesProcess(is_interpolate=True, interval_time=5)

        prev_feature_pipeline = Pipeline([("process", prev_featuresprocess)])
        new_feature_pipeline = Pipeline([("process", new_featuresprocess)])

        prev_result = prev_feature_pipeline.fit_transform(config['ring_data_dict'])
        new_result = new_feature_pipeline.fit_transform(config['ring_data_dict'])
        del prev_result["spo2_mean"]
        del prev_result["spo2_max"]
        del prev_result["spo2_min"]
        del new_result["spo2_mean"]
        del new_result["spo2_max"]
        del new_result["spo2_min"]
        prev_result["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in prev_result["time"]]
        new_result["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in new_result["time"]]
        assert prev_result == new_result
        print(f"Test {i+1} passed: Results are identical.")


def test_HealthModel():
    from SOXAI_SDK.health_model import HealthModel as new_HealthModel
    from SOXAI_SDK.health_model_bk import HealthModel as prev_HealthModel
    from SOXAI_SDK.preprocessing import TimeFilterFeatures, FeaturesProcess
    from SOXAI_SDK.preprocessing_bk import FeaturesProcess as bk_FeaturesProcess
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline

    FeaturesProcess_CONFIG_FILE = [
        "resources/fixtures/debug_config_5min_no_interpolate.json",
        "resources/fixtures/debug_config_5min_with_interpolate.json",
        "resources/fixtures/debug_config_5min_daytime_no_interpolate.json",
    ]

    process = FeaturesProcess(is_interpolate=True, interval_time=5)
    process_bk = bk_FeaturesProcess()
    time_filter_not_sleep = TimeFilterFeatures('day')

    for i, config_path in enumerate(FeaturesProcess_CONFIG_FILE):
        with open(config_path, 'r') as f:
            config = json.load(f)

        prev_healthmodel = prev_HealthModel()
        new_healthmodel = new_HealthModel(interval_time=5)

        prev_health_pipeline = Pipeline([("process", process_bk), ("time_filter", time_filter_not_sleep), ("health", prev_healthmodel)])
        new_health_pipeline = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("health", new_healthmodel)])

        prev_result_detail_data, prev_result_daily_data = prev_health_pipeline.fit_transform(config['ring_data_dict'])
        new_result_detail_data, new_result_daily_data = new_health_pipeline.fit_transform(config['ring_data_dict'])
        del prev_result_detail_data["blood_pressure"]
        del prev_result_detail_data["spo2_min"]
        del prev_result_detail_data["spo2_max"]
        del prev_result_detail_data["spo2_mean"]
        del new_result_detail_data["blood_pressure"]
        del new_result_detail_data["spo2_min"]
        del new_result_detail_data["spo2_max"]
        del new_result_detail_data["spo2_mean"]
        del prev_result_daily_data["health_blood_pressure"]
        del new_result_daily_data["health_blood_pressure"]
        prev_result_detail_data["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in prev_result_detail_data["time"]]
        new_result_detail_data["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in new_result_detail_data["time"]]
        assert prev_result_detail_data == new_result_detail_data
        assert prev_result_daily_data == new_result_daily_data
        print(f"Test {i+1} passed: Results are identical.")

def test_ActivityModel():
    from SOXAI_SDK.activity_model import ActivityModel as new_ActivityModel
    from SOXAI_SDK.activity_model_bk import ActivityModel as prev_ActivityModel
    from SOXAI_SDK.preprocessing import TimeFilterFeatures, FeaturesProcess
    from SOXAI_SDK.preprocessing_bk import FeaturesProcess as bk_FeaturesProcess
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline

    FeaturesProcess_CONFIG_FILE = [
        "resources/fixtures/debug_config_5min_with_sleep_seq.json",
        "resources/fixtures/debug_config_5min_with_interpolate.json",
        "resources/fixtures/debug_config_5min_daytime_no_interpolate.json",
    ]

    process = FeaturesProcess(is_interpolate=True, interval_time=5)
    process_bk = bk_FeaturesProcess()
    time_filter_not_sleep = TimeFilterFeatures('day')

    for i, config_path in enumerate(FeaturesProcess_CONFIG_FILE):
        with open(config_path, 'r') as f:
            config = json.load(f)

        prev_activitymodel = prev_ActivityModel(user_info=config['user_info'])
        new_activitymodel = new_ActivityModel(interval_time=5, user_info=config['user_info'])

        prev_activity_pipeline = Pipeline([("process", process_bk), ("time_filter", time_filter_not_sleep), ("activity", prev_activitymodel)])
        new_activity_pipeline = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("activity", new_activitymodel)])

        prev_result_detail_data, prev_result_daily_data, prev_categories = prev_activity_pipeline.fit_transform(config['ring_data_dict'])
        new_result_detail_data, new_result_daily_data, new_categories = new_activity_pipeline.fit_transform(config['ring_data_dict'])
        del prev_result_detail_data["spo2_min"]
        del prev_result_detail_data["spo2_max"]
        del prev_result_detail_data["spo2_mean"]
        del new_result_detail_data["pim"]
        del new_result_detail_data["spo2_min"]
        del new_result_detail_data["spo2_max"]
        del new_result_detail_data["spo2_mean"]
        prev_result_detail_data["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in prev_result_detail_data["time"]]
        new_result_detail_data["time"] = [t.strftime("%Y-%m-%d %H:%M:%S%z") for t in new_result_detail_data["time"]]
        for key, value_list in prev_result_detail_data.items():
            # print(f" --------- {key} --------- ")
            prev = [x for x in value_list if type(x) in [int, float] and not np.isnan(x)]
            new = [x for x in new_result_detail_data[key] if type(x) in [int, float] and not np.isnan(x)]
            assert prev == new
        assert prev_result_daily_data == new_result_daily_data
        print(prev_categories)
        print(new_categories)
        assert prev_categories == new_categories
        print(f"Test {i+1} passed: Results are identical.")


if __name__ == "__main__":
    main()