import pandas as pd
import numpy as np
from .util.time import change_to_local_time, spilt_df_with_day_list
from .preprocessing import TimeFilterFeatures, FeaturesProcess
from sklearn.pipeline import Pipeline
from sklearn import set_config
from sklearn.utils import estimator_html_repr

# InfluxDBのカラム名とPython内部で使用するカラム名のマッピング定数
# Constants for mapping between InfluxDB column names and Python internal column names
INFLUX_DB_FEATURES = [
    "_time",
    "hr",
    "hrv",
    "r",
    "dc",
    "zc",
    "steps",
    "acti",
    "temperature",
    "sleep_f",
    "wearing_f",
    "chg",
    "lf_hf",
    "act_mlc",
    "respirate_rate",
    "ahi",
    "ppg_config_0",
    "sleep_seq",
    "FW_version"
]

PYTHON_FEATURES = [
    "time",
    "hr",
    "hrv",
    "r",
    "dc",
    "zc",
    "steps",
    "actI",
    "T",
    "sleep_f",
    "wearing",
    "chg",
    "lf_hf",
    "act_mlc",
    "respirate_rate",
    "ahi",
    "ppg_config_0",
    "sleep_seq",
    "FW_version"
]

# Firestore/非InfluxDB用のカラム名マッピング
# Column name mapping for Firestore/non-InfluxDB
FIRESTORE_DB_FEATURES = [
    "time",
    "hr",
    "hrv",
    "r",
    "dc",
    "zc",
    "steps",
    "acti",
    "temperature",
    "sleep_f",
    "wearing_f",
    "chg",
]

FIRESTORE_PYTHON_FEATURES = [
    "time",
    "hr",
    "hrv",
    "r",
    "dc",
    "zc",
    "steps",
    "actI",
    "T",
    "sleep_f",
    "wearing",
    "chg",
]

detail_keys_dict = {
    'feature': ['time', 'hr_mean', 'hr_max', 'hr_min', 'hrv_mean', 'hrv_max', 'hrv_min', 'spo2_mean', 'spo2_max',
                'spo2_min',
                'actigraph', 'sleep', 'calorie', 'steps', 'T', 'wear', 'valid', 'dc', 'lf_hf', 'act_mlc'],
    'activity': ['time', 'actigraph', 'calorie', 'steps', 'act_mlc'],
    'health': ['time', 'hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T'],
    'sleep': ['time', 'hr_mean', 'hrv_mean', 'respiration', 'ahi', 'sleep', 'sleep_1min']
}

daily_keys_dict = {
    "feature": [],
    "activity": [
        "activity_score",
        "activity_calories",
        "activity_steps",
        "activity_ree_calories",
    ],
    "health": [
        "health_score",
        "health_hr",
        "health_hr_min",
        "health_hr_max",
        "health_hrv",
        "health_hrv_min",
        "health_hrv_max",
        "health_stress",
        "health_stress_min",
        "health_stress_max",
        "health_spo2",
        "health_spo2_min",
        "health_spo2_max",
        "health_temperature",
        "health_temperature_min",
        "health_temperature_max",
        "health_blood_pressure",
    ],
    "sleep": [
        "sleep_start_time",
        "sleep_start_time_include_latency",
        "sleep_end_time",
        "sleep_total_time",
        "sleep_total_time_include_latency",
        "sleep_rem_time",
        "sleep_n1_time",
        "sleep_n2_time",
        "sleep_n3_time",
        "sleep_score",
        "sleep_nap_time",
        "sleep_nap_data",
        "sleep_hr_mean",
        "sleep_hr_min",
        "sleep_hrv_mean",
        "sleep_respiration_rate",
        "sleep_ahi_max",
        "sleep_latency",
        "sleep_awake_time",
        "sleep_awake_time_include_latency",
        "sleep_total_time_exclude_awake",
        "sleep_light_time",
        "sleep_deep_time",
        "sleep_efficiency_include_latency",
        "sleep_spo2_mean",
        "sleep_spo2_min",
        "sleep_spo2_max",
    ],
}

apply_func_on = lambda func, x: list(map(func, np.array(x)))
take_nonzero_mean = lambda x: 0 if np.all(np.array(x) == 0) else np.mean(np.array(x)[np.nonzero(x)], dtype=int)
take_nanmax = lambda x: 0 if np.all(pd.isna(x)) else int(np.nanmax(x))
take_nonzero_nanmean_float = lambda x: 0.0 if np.all(np.equal(x, 0) | pd.isna(x)) else np.nanmean(np.array(x)[np.nonzero(x)], dtype=float)
take_nonzero_min = lambda x: 0 if np.all(np.array(x) == 0) else int(min([i for i in x if i > 0]))
take_nonzero_max = lambda x: 0 if np.all(np.array(x) == 0) else int(max([i for i in x if i > 0]))
take_nonzero_nanmax = lambda x: (0 if np.all(np.equal(x, 0) | pd.isna(x))else int(np.nanmax(np.array(x)[(np.array(x) != 0) & ~pd.isna(x)])))
take_nonzero_nanmin = lambda x: ( 0 if np.all(np.equal(x, 0) | pd.isna(x))else int(np.nanmin(np.array(x)[(np.array(x) != 0) & ~pd.isna(x)])))

def linear_score_model(value, p1=(2000, 10), p2=(10000, 100)):
    """convert a value to score, socre will saturate at p1 and p2, and will be linear between tow points

    Args:
        value (int,float): value which need convert to score
        p1 (tuple, optional): saturate point 1. Defaults to (2000, 10 ).
        p2 (tuple, optional): saturate point 2. Defaults to (10000,100).

    Returns:
        int: score value
    """
    diff_p = (p2[0] - p1[0], p2[1] - p1[1])
    linear_f = lambda x: p1[1] + (diff_p[1]) * ((x - p1[0]) / diff_p[0])
    if value < p1[0]:
        return int(p1[1])
    elif value >= p1[0] and value < p2[0]:
        return int(linear_f(value))
    else:
        return int(p2[1])


# def test_activity_socre():
#     step_arr = np.arange(500,15000,200)
#     plt.plot(step_arr,list(map(activity_socre,step_arr)))


def inplace_dict_keys(input_dict, sel_keys, output_keys):
    for old_key, new_key in zip(sel_keys, output_keys):
        if old_key in input_dict.keys() and old_key != new_key:
            input_dict[new_key] = input_dict.pop(old_key)
    # Use .get() with default None to handle missing keys gracefully
    return {key: input_dict.get(key, None) for key in output_keys}


def data_process(
        ring_data_dict, process_type='sleep', user_info: dict = None, is_activity_category: bool = False,
        query_day: str = None, interval_time = 1, user_input: dict = None
        ):
    """interface for processing the ring raw data,

    Args:
        ring_data_dict (dict): ring raw features data,
        process_type (str, optional): call different ML model by this process_type. Defaults to 'sleep'.
        user_input (dict, optional): optional user overrides. For sleep processing, accepts
            ``sleep_start`` and ``sleep_end`` as ISO-format datetime strings (timezone recommended,
            e.g. ``"2024-01-01T22:00:00+09:00"``). When provided, the sleep cluster that best
            overlaps this window is promoted to main sleep; other clusters are output as naps.

    Returns:
        dict: include 'detail' and 'daily_info' keys, detail include extracted features include time series,
                      'daily_info' include summarized data,
    """
    from .sleep_model import SleepModel
    from .activity_model import ActivityModel
    from .health_model import HealthModel

    detail_keys = detail_keys_dict[process_type]
    daily_keys = daily_keys_dict[process_type]
    time_filter_not_sleep = TimeFilterFeatures('day')

    if process_type == 'sleep':
        # Resolve user sleep window from user_input
        user_sleep_window = None
        if user_input is not None:
            if user_input.get('sleep_start') or user_input.get('sleep_end'):
                user_sleep_window = {
                    'sleep_start': user_input.get('sleep_start'),
                    'sleep_end': user_input.get('sleep_end'),
                }
                print('obtained user_input sleep window', user_sleep_window)

        # calculate daily info based on
        sleep = SleepModel(sleep_latency=10, interval_time=interval_time, user_sleep_window=user_sleep_window)
        
        # User input of time shift has been processed inside the sleep model, so no need to clip query day time window here. The sleep model will handle the time shift and adjust the sleep window accordingly.

        # if user_info is not None and user_info.get('sleep_time_shift') is not None:
        #     shift_start_mins = user_info['sleep_time_shift']['start']
        #     shift_end_mins = user_info['sleep_time_shift']['end']
        #     print('obtained user input sleep_time_shift', user_info['sleep_time_shift'])
        #     time_filter_sleep = TimeFilterFeatures(
        #         "custom",
        #         query_day=query_day,
        #         custom_start_time_mins=shift_start_mins,
        #         custom_end_time_mins=shift_end_mins,
        #     )
        # else:
        time_filter_sleep = TimeFilterFeatures(
            "sleep",
            query_day=query_day,
        )

        try:
            # make pipeline
            process = FeaturesProcess(interval_time=interval_time)
            sleep_pipeline = Pipeline([("process", process), ("time_filter", time_filter_sleep), ("sleep", sleep)])
            # run pipeline
            features, daily_info = sleep_pipeline.fit_transform(ring_data_dict)
            # if interval_time is not 5, need re-calculate with 5 mins interval for daily info
            if interval_time != 5:
                process = FeaturesProcess(interval_time=5)
                sleep_pipeline_5min = Pipeline([("process", process), ("time_filter", time_filter_sleep), ("sleep", sleep)])
                _, daily_info = sleep_pipeline_5min.fit_transform(ring_data_dict)
        except Exception:
            features, daily_info = None, None

        if not features or not daily_info:
            return {
                'detail': {key: [] for key in detail_keys},
                'daily_info': {key: [] if key == 'sleep_nap_data' else (0 if key not in ['sleep_start_time' ,'sleep_end_time' ,"sleep_start_time_include_latency"] else None) for key in daily_keys}
            }

        model_keys = ['sleep_start_time', 'sleep_start_time_include_latency', 'sleep_end_time','sleep_total_time','sleep_total_time_include_latency',
                      'sleep_rem_time', 'sleep_n1_time', 'sleep_n2_time', 'sleep_n3_time', 'sleep_score', 'sleep_nap_time','sleep_nap_data', 'sleep_hr_mean', 'sleep_hr_min', 'sleep_hrv_mean',
                      'sleep_respiration_rate', 'sleep_ahi_max', 'sleep_latency', 'sleep_awake_time','sleep_awake_time_include_latency', 'sleep_total_time_exclude_awake',
                      'sleep_light_time','sleep_deep_time', 'sleep_efficiency_include_latency', 'sleep_spo2_mean', 'sleep_spo2_min', 'sleep_spo2_max']
        daily_keys = daily_keys_dict["sleep"]
        daily_info = inplace_dict_keys(daily_info, model_keys, daily_keys)
    elif process_type == 'feature':
        process = FeaturesProcess(interval_time=interval_time)
        daily_info = {}
        feature_pipeline = Pipeline([("process", process)])
        features = feature_pipeline.fit_transform(ring_data_dict)
    elif process_type == 'activity':
        # calculate daily info based on features
        try:
            # make process and model
            process = FeaturesProcess(interval_time=interval_time)
            activity = ActivityModel(user_info)
            # make pipeline
            activity_pipeline = Pipeline(
                [("process", process), ("time_filter", time_filter_not_sleep), ("activity", activity)])
            # run pipeline
            features, daily_info, activity_category = activity_pipeline.fit_transform(ring_data_dict)
            # if interval_time is not 5, need re-calculate with 5 mins interval for daily info
            if interval_time != 5:
                process = FeaturesProcess(interval_time=5)
                activity_pipeline_5min = Pipeline(
                    [("process", process), ("time_filter", time_filter_not_sleep), ("activity", activity)])
                _, daily_info, activity_category = activity_pipeline_5min.fit_transform(ring_data_dict)
        except Exception:
            features, daily_info, activity_category = None, None, None

        if not features or not daily_info:
            return {
                'detail': {key: [] for key in detail_keys},
                'daily_info': {key: 0 for key in daily_keys},
                'activity_category': []
            }
    elif process_type == 'health':
        # calculate daily info based on features
        try:
            process = FeaturesProcess(interval_time=interval_time)
            health = HealthModel()
            health_pipeline = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("health", health)])
            features, daily_info = health_pipeline.fit_transform(ring_data_dict)
            # if interval_time is not 5, need re-calculate with 5 mins interval for daily info
            if interval_time != 5:
                process = FeaturesProcess(interval_time=5)
                health = HealthModel()
                health_pipeline_5min = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("health", health)])
                _, daily_info = health_pipeline_5min.fit_transform(ring_data_dict)
        except Exception:
            features, daily_info = None, None

        if not features or not daily_info:
            return {
                'detail': {key: [] for key in detail_keys},
                'daily_info': {key: 0 for key in daily_keys}
            }
    else:
        return {'detail': {}, 'daily_info': {}}

    # save pipeline diagram html file.
    # fill in pipeline name you want to save.
    # set_config(display='diagram')
    # with open('my_estimator.html', 'w') as f:
    #     f.write(estimator_html_repr(sleep_pipeline))

    return_dict = {'detail': {key: features[key] for key in detail_keys},
                   'daily_info': {key: daily_info[key] for key in daily_keys}}
    if not is_activity_category:
        return return_dict
    else:
        return_dict.update({'activity_category': activity_category})
        return return_dict


def rename_df_column(df, select_features, output_feature_names):
    """DataFrameのカラム名を変換する。欠けているカラムはNaNで埋める。
    Rename DataFrame columns. Missing columns are filled with NaN.

    Args:
        df: pandas DataFrame
        select_features: 選択するカラム名のリスト / List of column names to select
        output_feature_names: 変換後のカラム名のリスト / List of output column names

    Returns:
        カラム名が変換されたDataFrame / DataFrame with renamed columns
    """
    working_df = df.copy()
    for feature in select_features:
        if feature not in working_df.columns:
            working_df[feature] = np.nan
    return working_df[select_features].rename(
        columns=dict(zip(select_features, output_feature_names))
    )


def convert_to_ML_feature(db_features_dict, influx_db=False):
    ring_raw_data = pd.DataFrame(db_features_dict)
    if influx_db:
        db_features = INFLUX_DB_FEATURES
        python_features = PYTHON_FEATURES
    else:
        db_features = FIRESTORE_DB_FEATURES
        python_features = FIRESTORE_PYTHON_FEATURES
    ring_raw_data = rename_df_column(ring_raw_data, db_features, python_features).copy()
    return ring_raw_data.to_dict('list')


def get_influx_db_feature(csv_file_name, day_list, local_time_zone_minus):
    time_zone_mins = local_time_zone_minus
    db_raw_data = pd.read_csv(csv_file_name)
    df = pd.DataFrame(convert_to_ML_feature(db_raw_data, influx_db=True))
    df = change_to_local_time(df, time_zone_mins)
    df_list = spilt_df_with_day_list(df, day_list, time_zone_mins, to_feature_list=True)
    return df_list

    # features = df_list['2023-01-31'].to_dict('list')

def post_data_process(sleep_data: dict, act_data: dict, health_data: dict) -> tuple[dict, dict, dict]:
    '''
    A function for post processing of sleep, activity, and health data.
    
    Args:
        sleep_data (dict): Output data of the sleep model.
        act_data (dict): Output data of the activity model.
        health_data (dict): Output data of the health model.
    
    Returns:
        sleep_data (dict): Post-processed data of the sleep model.
        act_data (dict): Post-processed data of the activity model.
        health_data (dict): Post-processed data of the health model.
    '''
    sleep_idx = get_sleep_indices(sleep_data)
    sleep_times = np.array(sleep_data['detail']['time'])[sleep_idx]
    
    act_data = remove_steps_cals_during_sleep(sleep_times, act_data)
    health_data = update_sleep_health_values(sleep_times, sleep_idx, sleep_data, health_data)
    return sleep_data, act_data, health_data

def remove_steps_cals_during_sleep(sleep_times: np.ndarray, act_data: dict) -> dict:
    '''
    Removes steps and activity cals detected during sleep using sleep-wake detection.
    
    Args:
        sleep_times (np.ndarray): Array of timestamps corresponding to sleep periods.
        act_data (dict): Output data of the activity model.
    
    Returns:
        act_data (dict): Post-processed data of the activity model with steps and active calories during sleep removed.
    '''
    
    if sleep_times.size == 0: # No sleep detected
        return act_data
    
    sleep_idx_act = np.where(np.isin(np.array(act_data['detail']['time']), sleep_times))[0]
    if sleep_idx_act.size == 0: # No overlap between sleep and activity data
        return act_data
    
    steps = np.array(act_data['detail']['steps'])
    cals = np.array(act_data['detail']['calorie'])
    sleep_steps_count = np.nansum(steps[sleep_idx_act])
    sleep_cal_count = np.nansum(cals[sleep_idx_act])
    
    # Replace false steps and active cals with 0 at sleep indices
    steps[sleep_idx_act] = 0
    cals[sleep_idx_act] = 0
    act_data['detail']['steps'] = steps.tolist()
    act_data['detail']['calorie'] = cals.tolist()
    
    # Remove false steps and active cals from total
    act_data['daily_info']['activity_steps'] -= int(sleep_steps_count)
    act_data['daily_info']['activity_calories'] -= int(sleep_cal_count)
    
    return act_data

def get_sleep_indices(sleep_data: dict) -> np.ndarray:
    '''
    Helper function to extract sleep indices from sleep data.
    
    Args:
        sleep_data (dict): Output data of the sleep model.
        
    Returns:
        np.ndarray: The sleep indices.
    '''
    wake_label = -1
    return np.where(np.array(sleep_data['detail']['sleep']) != wake_label)[0]

def update_sleep_health_values(sleep_times: np.ndarray, sleep_idx: np.ndarray, sleep_data: dict, health_data: dict) -> dict:
    '''
    Updates the HR and HRV values of the health model to reflect their sleep values (additional filtering).
    
    Args:
        sleep_idx (np.ndarray): The sleep indices.
        sleep_times (np.ndarray): The sleep timestamps.
        sleep_data (dict): Output data of the sleep model.
        health_data (dict): Output data of the health model.
    
    Returns:
        health_data (dict): Post-processed data of the health model with HR and HRV values updated.
    '''
    
    if sleep_idx.size == 0:
        return health_data

    health_times = np.array(health_data['detail']['time'])
    overlapping_times = np.intersect1d(sleep_times, health_times)
    if overlapping_times.size == 0:
        return health_data

    # Get indices into each array for only the overlapping times
    sleep_idx_matched = np.where(np.isin(sleep_times, overlapping_times))[0]
    health_idx_matched = np.where(np.isin(health_times, overlapping_times))[0]

    hr = np.array(health_data['detail']['hr_mean'])
    hrv = np.array(health_data['detail']['hrv_mean'])

    hr[health_idx_matched] = np.array(sleep_data['detail']['hr_mean'])[sleep_idx[sleep_idx_matched]]
    hrv[health_idx_matched] = np.array(sleep_data['detail']['hrv_mean'])[sleep_idx[sleep_idx_matched]]

    health_data['detail']['hr_mean'] = hr.tolist()
    health_data['detail']['hrv_mean'] = hrv.tolist()
    
    # Update daily_info
    health_data['daily_info']["health_hr"] = int(take_nonzero_nanmean_float(health_data['detail']['hr_mean']))
    health_data['daily_info']["health_hr_min"] = int(take_nonzero_nanmin(health_data['detail']['hr_mean']))
    health_data['daily_info']["health_hr_max"] = int(take_nonzero_nanmax(health_data['detail']['hr_mean']))
    health_data['daily_info']["health_hrv"] = int(take_nonzero_nanmean_float(health_data['detail']['hrv_mean']))
    health_data['daily_info']["health_hrv_min"] = int(take_nonzero_nanmin(health_data['detail']['hrv_mean']))
    health_data['daily_info']["health_hrv_max"] = int(take_nonzero_nanmax(health_data['detail']['hrv_mean']))

    return health_data