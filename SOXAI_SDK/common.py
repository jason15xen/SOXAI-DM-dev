from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np


detail_keys_dict = { 
    'feature': ['time', 'hr_mean', 'hr_max', 'hr_min', 'hrv_mean', 'hrv_max', 'hrv_min', 'spo2_mean', 'spo2_max', 'spo2_min',
                'actigraph', 'sleep', 'calorie', 'steps', 'T', 'wear', 'valid', 'dc', 'lf_hf'],
    'activity': ['time', 'actigraph', 'calorie', 'steps'],
    'health': ['time', 'hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T'],
    'sleep': ['time', 'hr_mean', 'hrv_mean', 'sleep']
}

daily_keys_dict = {
    'feature': [],
    'activity': ['activity_score', 'activity_calories', 'activity_steps'],
    'health': ['health_score', 'health_hr', 'health_hrv', 'health_stress', 'health_spo2', 'health_temperature',
               'health_blood_pressure'],
    'sleep': ['sleep_start_time', 'sleep_end_time', 'sleep_total_time', 'sleep_rem_time', 'sleep_n1_time', 'sleep_n2_time',
              'sleep_n3_time', 'sleep_score', 'sleep_nap_time']
}

apply_func_on = lambda func, x: list(map(func, np.array(x)))


def plot_data(data, title=""):
    import matplotlib.pyplot as plt
    # import matplotlib.dates as mdates
    pd.options.plotting.backend = "matplotlib"
    pd.DataFrame(data['detail']).plot(style='.-', x='time', subplots=True, figsize=(12, 8), title=title)
    daily_info = data['daily_info']
    str_output = str(daily_info)
    ax = plt.gca()
    print(str_output)
    # # Set format, plot dailyinfo text
    try:
        # ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        xbound = ax.get_xbound()
        ybound = ax.get_ybound()
        y_offset = ybound[0] - (ybound[1] - ybound[0])
        ax.text(xbound[0], y_offset, str_output, size=8)
    except:
        return None
    # print(str_output)
    # plt.show()


def time_filter_feature(features, is_sleep=True, query_day=None):
    # local_time =  pd.Timestamp(features['time'][ -10 ]).date()
    # tzinfo = features['time'][0].tz
    try:
        JST_tzinfo = timezone(timedelta(hours=9))
        time_start = features['time'][0]
        time_end = features['time'][-1]
        if isinstance(time_start, pd.Timestamp):
            tzinfo = time_start.tz if time_start.tz is not None else JST_tzinfo
            if time_start.tz is None:
                feature_starttime = time_start.tz_localize(tzinfo)
                feature_endtime = time_end.tz_localize(tzinfo)
            else:
                feature_starttime = time_start
                feature_endtime = time_end
        else:
            tzinfo = JST_tzinfo
            feature_starttime = pd.Timestamp(features['time'][0], tzinfo=tzinfo)
            feature_endtime = pd.Timestamp(features['time'][-1], tzinfo=tzinfo)

        time_delta = pd.Timestamp(feature_endtime.date(), tzinfo=tzinfo) - pd.Timestamp(feature_starttime.date(),
                                                                                        tzinfo=tzinfo)
        if time_delta >= pd.Timedelta('24h'):
            if query_day is None:
                local_time = pd.Timestamp(feature_endtime.date(), tzinfo=tzinfo)
            else:
                local_time = pd.Timestamp(query_day, tzinfo=tzinfo)
            df = pd.DataFrame(features)
            if is_sleep:
                start_time = local_time + pd.Timedelta('-4h')
                end_time = local_time + pd.Timedelta('20h')
            else:
                start_time = local_time + pd.Timedelta('0h')
                end_time = local_time + pd.Timedelta('23h59min')
            query_str = "time >= \' " + start_time.isoformat() + "\' & time <= \'" + end_time.isoformat() + " \' "
            # print(query_str)
            filter_feature = df.query(query_str).copy().to_dict("list")
            print('model input start_time:', filter_feature['time'][0], 'data end_time:', filter_feature['time'][-1])
            return filter_feature
        else:
            return features
    except:
        return features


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


def filter_valid(features):
    df = pd.DataFrame(features)
    # fill nan into columns except time column
    df.loc[df['valid'] == 0, df.columns != 'time'] = np.NaN
    return df.to_dict('list')


def inplace_dict_keys(input_dict, sel_keys, output_keys):
    for old_key, new_key in zip(sel_keys, output_keys):
        if old_key in input_dict.keys() and old_key != new_key:
            input_dict[new_key] = input_dict.pop(old_key)
    return {key: input_dict[key] for key in output_keys}


def data_process(ring_data_dict, process_type='sleep', user_info: dict = None):
    """interface for processing the ring raw data,

    Args:
        ring_data_dict (dict): ring raw features data,
        process_type (str, optional): call different ML model by this process_type. Defaults to 'sleep'.

    Returns:
        dict: include 'detail' and 'daily_info' keys, detail include extracted features include time series,
                      'daily_info' include summarized data,
    """
    from .sleep_model import SleepModel
    from .activity_model import ActivityModel
    from .health_model import HealthModel
    
    detail_keys = detail_keys_dict[process_type]
    daily_keys = daily_keys_dict[process_type]
    process_type_list = detail_keys_dict.keys()
    if process_type in process_type_list:
        features = process(ring_data_dict)
    if process_type == 'sleep':
        # calculate daily info based on features
        features, daily_info = SleepModel.sleep_calculation(time_filter_feature(features, is_sleep=True), sleep_latency=10,
                                           n_class=4)
        model_keys = ["start_time", "end_time", "total_sleep_time", "REM_time", "n1_time", "n2_time", "n3_time",
                      "sleep_score", "nap_time"]
        daily_info = inplace_dict_keys(daily_info, model_keys, daily_keys)
    elif process_type == 'feature':
        daily_info = {}
        # calculate daily info based on features
    elif process_type == 'activity':
        # calculate daily info based on features
        features, daily_info = ActivityModel.activity_calculation(time_filter_feature(features, is_sleep=False), user_info=user_info)
    elif process_type == 'health':
        # calculate daily info based on features
        features, daily_info = HealthModel.health_calculation(time_filter_feature(features, is_sleep=False))
    else:
        return {'detail': {}, 'daily_info': {}}

    return {'detail': {key: features[key] for key in detail_keys},
            'daily_info': {key: daily_info[key] for key in daily_keys}}


def process(features_ring_dict, smooth_window=10, valid_latency=30, HR_calibration=23.5 / 25):
    # Get features from the input dict
    time0 = features_ring_dict['time']
    if not isinstance(time0[0], datetime):
        time = [pd.to_datetime(k) for k in time0]
    else:
        time = time0

    hr = [HR_calibration * k for k in features_ring_dict['hr']]
    hrv = features_ring_dict['hrv']
    r = features_ring_dict['r']
    dc = features_ring_dict['dc']
    zc = features_ring_dict['zc']
    steps = features_ring_dict['steps']
    actI = features_ring_dict['actI']
    sleep_f = features_ring_dict['sleep_f']
    wear = features_ring_dict['wearing']
    chg = features_ring_dict['chg']
    temperature = features_ring_dict['T']
    if "lf_hf" in features_ring_dict.keys():
        lf_hf = features_ring_dict['lf_hf']

    # Get the valid check tag
    valid = get_valid(time, wear, chg, dc, valid_latency)
    # Define the lambda function that sets the invalid data to 0
    remove_invalid = lambda feature: [valid[i] * k for i, k in enumerate(feature)]
    hr = remove_invalid(hr)
    hrv = remove_invalid(hrv)
    r = remove_invalid(r)
    dc = remove_invalid(dc)
    zc = remove_invalid(zc)
    steps = remove_invalid(steps)
    if "lf_hf" in features_ring_dict.keys():
        lf_hf = remove_invalid(lf_hf)

    # 1. First stage process, getting features from the raw ring-data, processed
    spo2 = get_Spo2(r, dc)
    hr_mean, hr_max, hr_min = smooth(time, hr, smooth_window)
    hrv_mean, hrv_max, hrv_min = smooth(time, hrv, smooth_window)
    spo2_mean, spo2_max, spo2_min = smooth(time, spo2, smooth_window)
    if "lf_hf" in features_ring_dict.keys():
        lf_hf_mean = lf_hf
    #     lf_hf_mean, lf_hf_max, lf_hf_min  = smooth(time, lf_hf, 10)

    # Use another dict to save the features after process
    features_processed_dict = {
        'time': time,
        'hr_mean': remove_invalid(hr_mean),
        'hr_max': remove_invalid(hr_max),
        'hr_min': remove_invalid(hr_min),
        'hrv_mean': remove_invalid(hrv_mean),
        'hrv_max': remove_invalid(hrv_max),
        'hrv_min': remove_invalid(hrv_min),
        'spo2_mean': remove_invalid(spo2_mean),
        'spo2_max': remove_invalid(spo2_max),
        'spo2_min': remove_invalid(spo2_min),
        'actigraph': zc,
        'sleep': sleep_f,
        'calorie': remove_invalid(steps),
        'steps': remove_invalid(steps),
        'T': remove_invalid(temperature),
        'wear': wear,
        'valid': valid,
        'dc': dc
    }
    if "lf_hf" in features_ring_dict.keys():
        features_processed_dict['lf_hf'] = remove_invalid(lf_hf_mean)
    return features_processed_dict


# this is for pre_process of the HR, HRv, SPO2, actIntensity, temperature
def smooth(time, data, window_time=10):
    data_mean = []
    data_max = []
    data_min = []
    
    data_df = pd.DataFrame({'time':time, 'data': data})
    data_df['data'] = data_df['data'].replace(0, np.nan)
    data_df['data'] = data_df['data'].interpolate(method='linear', limit_direction='both').replace(np.nan, 0)
    data = data_df['data'].tolist()

    num_data = len(data)
    data_mean.append(data[0])
    data_min.append(data[0])
    data_max.append(data[0])
    i = 1

    while i < num_data:
        window_start_time = time[i]
        window_end_time = time[i]
        j = i
        window_data = []
        while (window_end_time - window_start_time).total_seconds() / 60 < window_time and j < num_data:
            if data[j] > 0:
                window_data.append(data[j])
            window_end_time = time[j]
            j += 1
        if len(window_data) > 0:
            data_mean.append(sum(window_data) / len(window_data))
            data_min.append(min(window_data))
            data_max.append(max(window_data))
        else:
            last = data_mean[-1]
            data_mean.append(last)
            last = data_min[-1]
            data_min.append(last)
            last = data_max[-1]
            data_max.append(last)
        i += 1

    return data_mean, data_max, data_min


def get_valid(time, wear, chg, dc, valid_latency):
    valid = [0 for i in wear]
    valid[0] = wear[0] > 0 and chg[0] == 0
    valid_count = 0
    invalid_count = 0
    valid_start = False
    valid_last = False
    time_last = time[0]

    index_buffer = []
    valid_start_last = False
    if len(wear) > 1:
        for i in range(1, len(wear)):
            time_current = time[i]
            valid_current = wear[i] > 0 and chg[i] == 0 and dc[i] < 65000
            if valid_current:
                if valid_last:
                    valid_count += (time_current - time_last).total_seconds() / 60
                    index_buffer.append(i)
                else:
                    valid_count, invalid_count = 0, 0
                    index_buffer.clear()
            else:
                invalid_count += (time_current - time_last).total_seconds() / 60

            valid_last = valid_current
            time_last = time_current

            if valid_count >= valid_latency:
                valid_start = True
            if invalid_count > 0:
                valid_start = False
            if valid_start:
                if not valid_start_last:
                    for j in index_buffer:
                        valid[j] = 1
                valid[i] = 1
            valid_start_last = valid_start
    return valid


def spo2_r(r):
    SPO2 = -3.0 * r + 110
    if SPO2 > 100:
        SPO2 = 100
    return r


def get_Spo2(array_r, array_dc):
    return [spo2_r(k) for k in array_r]


def convert_to_ML_feature(db_features, influx_db=False):
    ring_raw_data = pd.DataFrame(db_features)
    if influx_db:
        db_features = ['_time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'acti', 'temperature', 'sleep_f', 'wearing_f',
                       'chg', 'lf_hf']
        python_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'actI', 'T', 'sleep_f', 'wearing', 'chg',
                           'lf_hf']
    else:
        db_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'acti', 'temperature', 'sleep_f', 'wearing_f',
                       'chg']
        python_features = ['time', 'hr', 'hrv', 'r', 'dc', 'zc', 'steps', 'actI', 'T', 'sleep_f', 'wearing', 'chg']
    rename_df_column = lambda df, select_features, output_feature_names: df[select_features].rename(
        columns=dict(zip(select_features, output_feature_names)))
    ring_raw_data = rename_df_column(ring_raw_data, db_features, python_features).copy()
    return ring_raw_data.to_dict('list')


def change_to_local_time(df, timedelta=540):
    import datetime
    tz_info = datetime.timezone(datetime.timedelta(minutes=timedelta))
    iso_time_str = lambda df_series: df_series.apply(
        lambda d: pd.Timestamp(d, tz=datetime.timezone.utc).replace(microsecond=0).tz_convert(tz_info).isoformat())
    df['time'] = iso_time_str(df['time'])
    return df


def generate_query_range(day_list, time_zone_offset_mins):
    # input: day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a list of query range in the format of [(start_time, end_time),...], start with preivous 20pm to today's 23:59pm
    import datetime
    if day_list is None:
        return None
    if isinstance(day_list, str):
        day_list = [day_list]
    tz_info = datetime.timezone(datetime.timedelta(minutes=time_zone_offset_mins))
    offset_local_time = lambda day, offset: pd.Timestamp(day, tz=tz_info) + pd.Timedelta( offset )
    query_range = [(offset_local_time(one_day, '-4h').isoformat(), offset_local_time(one_day, '+23h59m').isoformat())
                   for one_day in day_list]
    return query_range


def spilt_df_with_day_list(df, day_list, time_zone_offset_mins, to_feature_list=False):
    # input: df: a dataframe with a column named 'time'
    #        day_list: a list of day string in the format of 'YYYY-MM-DD'
    #        time_zone_offset_mins: the time zone offset in minutes
    # output: a dictionary of dataframe with key as day string and value as dataframe
    df_list = {}
    query_range = generate_query_range(day_list, time_zone_offset_mins)
    if query_range is None:
        return None
    for i in range(len(query_range)):
        print('queried df with time range:', query_range[i])
        one_df = df.query(
            'time>=\'{}\' and time<\'{}\''.format(query_range[i][0], query_range[i][1])).copy().reset_index(drop=True)
        if to_feature_list:
            df_list[day_list[i]] = one_df.to_dict('list')
        else:
            df_list[day_list[i]] = one_df
    return df_list


def get_influx_db_feature(csv_file_name, day_list, local_time_zone_minus):
    time_zone_mins = local_time_zone_minus
    db_raw_data = pd.read_csv(csv_file_name)
    df = pd.DataFrame(convert_to_ML_feature(db_raw_data, influx_db=True))
    df = change_to_local_time(df, time_zone_mins)
    df_list = spilt_df_with_day_list(df, day_list, time_zone_mins, to_feature_list=True)
    return df_list
    
    # features = df_list['2023-01-31'].to_dict('list')
