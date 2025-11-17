from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Literal
from .util.preprocess_to_5min import process_time

class TimeFilterFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, filter_type:Literal['sleep', 'day', 'custom'], query_day=None, custom_start_time_mins=None, custom_end_time_mins=None):
        # filter_type: 'sleep' or 'day' or 'custom'
        self.filter_type = filter_type
        self.query_day = query_day
        self.features = None
        self.custom_start_time_mins = custom_start_time_mins
        self.custom_end_time_mins = custom_end_time_mins

    def transform(self, features):
        return self.features

    def fit(self, features):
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

            if self.query_day is None:
                local_time = pd.Timestamp(feature_endtime.date(), tzinfo=tzinfo)
            else:
                local_time = pd.Timestamp(self.query_day, tzinfo=tzinfo)

            print("local_time--->", self.query_day, local_time)
            if self.filter_type == 'custom':
                if self.custom_start_time_mins is None or self.custom_end_time_mins is None:
                    raise Exception('custom_start_time_mins and custom_end_time_mins must be set')
                # shift -30 mins of start time to get sleep latency
                start_time_shift = self.custom_start_time_mins - 30
                start_time = local_time + pd.Timedelta(str(start_time_shift)+ 'min')
                end_time = local_time + pd.Timedelta(str(self.custom_end_time_mins) + 'min')
            else:
                if self.filter_type == 'sleep':
                    start_time = local_time + pd.Timedelta('-4h')
                    end_time = local_time + pd.Timedelta('20h')
                elif self.filter_type == 'day':
                    start_time = local_time + pd.Timedelta('0h')
                    end_time = local_time + pd.Timedelta('23h59min')
                else: 
                    # default
                    start_time = local_time + pd.Timedelta('0h')
                    end_time = local_time + pd.Timedelta('23h59min')

            df = pd.DataFrame(features)
            query_str = "time >= \'" + start_time.isoformat() + "\' & time <= \'" + end_time.isoformat() + " \' "

            filter_feature = df.query(query_str).copy().to_dict("list")
            if not filter_feature['time']:
                print(f"No data found for the time range: {start_time} to {end_time}")
                self.features = None 
                return self

            self.features = filter_feature
            return self

        except Exception as e:
            print(f"Error during filtering: {e}")
            self.features = None
            return self


class FeaturesProcess(BaseEstimator, TransformerMixin):
    def __init__(self, smooth_window=10, valid_latency=30, HR_calibration=23.5 / 25, is_interpolate=True, interval_time=5):
        self.smooth_window = smooth_window
        self.valid_latency = valid_latency
        self.HR_calibration = HR_calibration
        self.features_processed_dict = None
        self.is_interpolate = is_interpolate
        self.interval_time = interval_time

    def fit(self, features_ring_dict0):
        # recalculate interval_time based on the input data
        self.interval_time = recalculate_interval_time(
            features_ring_dict0.get("time", []), 
            self.interval_time
        )
        # aggregate to interval_time minutes
        features_ring_dict = process_time(features_ring_dict0, self.interval_time)
        # Get features from the input dict
        time0 = features_ring_dict['time']
        if not isinstance(time0[0], datetime):
            time = [pd.to_datetime(k) for k in time0]
        else:
            time = time0
        fw_version = features_ring_dict.get('FW_version', [1000])[0]
        generation_code = int((fw_version/1000)%10)
        fw_data_version = int(fw_version%1000)
        if generation_code == 2:
            hr = features_ring_dict['hr']
        else:
            hr = [self.HR_calibration * k for k in features_ring_dict['hr']]

        hrv = features_ring_dict['hrv']
        r = features_ring_dict['r']
        dc = features_ring_dict['dc']
        zc = features_ring_dict['zc']
        steps = features_ring_dict['steps']
        actI = features_ring_dict['actI']
        sleep_f = features_ring_dict['sleep_f']
        sleep_seq = features_ring_dict.get('sleep_seq', None)
        wear = features_ring_dict['wearing']
        chg = features_ring_dict['chg']
        temperature = features_ring_dict['T']
        act_mlc = features_ring_dict['act_mlc']
        if "lf_hf" in features_ring_dict.keys():
            lf_hf = features_ring_dict['lf_hf']
        ahi = features_ring_dict['ahi']
        respirate_rate = features_ring_dict['respirate_rate']
        ppg_config_0 = features_ring_dict['ppg_config_0']
        
        # Get the valid check tag
        wear = get_valid_wear(time, wear, hr, hrv, temperature, zc)
        valid = get_valid(time, wear, chg, dc, self.valid_latency)
        ppg_config_0_7, ppg_config_0_5 = get_valid_ahi(ppg_config_0)
        # if ppg_7 == 0 means ahi feature not open. so ahi = -1,
        # if ppg_7 == 1 means ahi feature open. but ppg_5 ==0 means green led is on, so ahi = 0
        ahi = [-1 if ppg_7 == 0 else ah * ppg_7 * ppg_5 for ah, ppg_7, ppg_5 in zip(ahi, ppg_config_0_7, ppg_config_0_5)]
        # Define the lambda function that sets the invalid data to 0
        remove_invalid = lambda feature: [valid[i] * k for i, k in enumerate(feature)]
        hr = remove_invalid(hr)
        hrv = remove_invalid(hrv)
        r = remove_invalid(r)
        dc = remove_invalid(dc)
        zc = remove_invalid(zc)
        steps = remove_invalid(steps)
        act_mlc = remove_invalid(act_mlc)
        ahi = remove_invalid(ahi)
        respirate_rate = remove_invalid(respirate_rate)
        if "lf_hf" in features_ring_dict.keys():
            lf_hf = remove_invalid(lf_hf)
            
        temp_filter = lambda x: x if 20 < x < 50 else 0
        hr_filter = lambda x: x if 40 < x < 150 else 0
        hr = [hr_filter(k) for k in hr]
        temperature = [temp_filter(k) for k in temperature]

        # 1. First stage process, getting features from the raw ring-data, processed
        act_mlc = create_act_mlc_list(act_mlc, self.interval_time)

        hr_mean, hr_max, hr_min = smooth(time, hr, self.smooth_window, self.is_interpolate)
        hrv_mean, hrv_max, hrv_min = smooth(time, hrv, self.smooth_window, self.is_interpolate)
        r_mean, r_max, r_min = smooth(time, r, self.smooth_window, self.is_interpolate)
        # calculate spo2
        spo2 = {}
        for r, label in zip([r_mean, r_max, r_min], ['spo2_mean', 'spo2_max', 'spo2_min']):
            spo2[label] = get_Spo2(r, generation_code, fw_data_version)
        if self.is_interpolate:
            for label in ['spo2_mean', 'spo2_max', 'spo2_min']:
                spo2[label] = self.interpolate_apo2(spo2[label])
        spo2['spo2_max'] = [spo2['spo2_max'][i] if spo2['spo2_max'][i]>= spo2['spo2_min'][i] else spo2['spo2_min'][i] for i in range(len(spo2['spo2_max']))] # temp solution from Jiabin
        # lf_hf_mean
        if "lf_hf" in features_ring_dict.keys():
            lf_hf_mean = lf_hf

        # Maintain sleep and zc sequences for sleep model
        initial_sleep_seq = pd.DataFrame({"time": pd.to_datetime(features_ring_dict0["time"]),
                                          "sleep": features_ring_dict0["sleep_f"], 
                                          "zc": features_ring_dict0['zc']})
        sequence_sleep, sequence_zc = [], []

        for i in range(len(time)):
            start_time = time[i]
            
            if i < len(time) - 1:
                end_time = time[i + 1]
                mask = (initial_sleep_seq["time"] >= start_time) & (initial_sleep_seq["time"] < end_time)
            else:
                mask = (initial_sleep_seq["time"] >= start_time) 
            
            sequence_sleep.append(initial_sleep_seq.loc[mask, "sleep"].tolist())
            sequence_zc.append(initial_sleep_seq.loc[mask, "zc"].tolist())
            
        if sleep_seq is None and any(len(sublist) > 1 for sublist in sequence_sleep):    
            sleep_seq = [sum(bit << i for i, bit in enumerate(seq)) for seq in sequence_sleep]
  
        # Use another dict to save the features after process
        self.features_processed_dict = {
            'time': time,
            'hr_mean': remove_invalid(hr_mean),
            'hr_max': remove_invalid(hr_max),
            'hr_min': remove_invalid(hr_min),
            'hrv_mean': remove_invalid(hrv_mean),
            'hrv_max': remove_invalid(hrv_max),
            'hrv_min': remove_invalid(hrv_min),
            'spo2_mean': remove_invalid(spo2.get('spo2_mean', [])),
            'spo2_max': remove_invalid(spo2.get('spo2_max', [])),
            'spo2_min': remove_invalid(spo2.get('spo2_min', [])),
            'actigraph': zc,
            'pim' : actI,
            'sleep': sleep_f,
            'calorie': remove_invalid(steps),
            'steps': remove_invalid(steps),
            'T': remove_invalid(temperature),
            'wear': wear,
            'valid': valid,
            'dc': dc,
            'act_mlc': act_mlc,
            'ahi': ahi,
            'respirate_rate': respirate_rate,
            'zc_seq': sequence_zc
        }
        
        if "lf_hf" in features_ring_dict.keys():
            self.features_processed_dict['lf_hf'] = remove_invalid(lf_hf_mean)
        if sleep_seq is not None:
            self.features_processed_dict['sleep_seq'] = sleep_seq
        return self

    def interpolate_apo2(self, apo2_list):
        apo2_list = pd.Series(apo2_list).replace(0, np.nan).interpolate(limit_direction='both').replace(np.nan, 0).to_list()
        return apo2_list

    def transform(self, features):
        return self.features_processed_dict

def recalculate_interval_time(time_data, interval_time):
    """
    Recalculates the interval time based on the most common time difference in the provided time data.
    1. Convert the list of datetime objects to a pandas Series.
    2. Calculate the time differences between adjacent timestamps and convert them to minutes.
    3. Determine the mode (most common value) of these time differences.
    4. If the initially specified interval_time is less than the mode, update interval_time to the mode.
    args:
        time_data: list of datetime objects representing timestamps
        interval_time: int, the initially specified interval time in minutes
    returns:
        int: the recalculated interval time in minutes
    """
    # Handle edge case where time_data has less than 2 timestamps
    if len(time_data) < 2:
        return interval_time

    # 1. Convert list of datetime objects to pandas Series
    time_series = pd.to_datetime(pd.Series(time_data))

    # 2. Calculate the time differences between adjacent timestamps and convert them to minutes
    intervals_in_minutes = time_series.diff().dt.total_seconds() / 60

    # 3. Determine the mode (most common value) of these time differences
    most_common_interval = intervals_in_minutes.mode()[0]

    if interval_time < most_common_interval:
        # 4. Update interval_time to the mode if it's less than the mode
        interval_time = most_common_interval

    return int(interval_time)


# this is for pre_process of the HR, HRv, SPO2, actIntensity, temperature
def smooth(time, data, window_time=10, is_interpolate=True):
    data_mean = []
    data_max = []
    data_min = []
    
    data_df = pd.DataFrame({'time':time, 'data': data})
    if is_interpolate:
        data_df['data'] = data_df['data'].replace(0, np.nan)
        data_df['data'] = data_df['data'].interpolate(method='linear', limit_direction='both').replace(np.nan, 0)
    else:
        data_df['data'] = data_df['data'].replace(np.nan, 0)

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
            data_mean.append(window_data[0])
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

def get_valid_wear(time, wear, hr, hrv, temperature, zc):
    
    df = pd.DataFrame({"time": time,
                       "hr": hr, "hrv": hrv,
                       "temperature": temperature,
                       "zc": zc})
    conditions = {
                    "hr": lambda x: (x > 10) & x.notna(),
                    "hrv": lambda x: (x > 0) & x.notna(),
                    "temperature": lambda x: (x > 30) & x.notna(),
                    "zc": lambda x: (x > 50) & x.notna()
                    }
    
    mask = pd.DataFrame({col: cond(df[col]) for col, cond in conditions.items()})
    valid_rows = mask.any(axis=1)
    
    if not valid_rows.any():
        wear = [0] * len(wear)
        return wear
    
    min_time = 60 * 60  # 1 hour
    wear = np.array(wear, dtype=int)
    groups = (valid_rows != valid_rows.shift()).cumsum()
    for _, group in df.groupby(groups):
        idxs = group.index
        if not valid_rows.loc[idxs[0]]:  
            duration = (df.loc[idxs[-1], "time"] - df.loc[idxs[0], "time"]).total_seconds()
            if duration > min_time:
                wear[df.index.get_indexer(idxs)] = 0

    return wear.tolist()
    
def get_valid(time, wear, chg, dc, valid_latency):
    valid = [0 for i in wear]
    # valid[0] = wear[0] > 0 and chg[0] == 0
    valid_count = 0
    invalid_count = 0
    valid_start = False
    valid_last = True
    time_last = time[0]

    index_buffer = []
    valid_start_last = False
    if len(wear) > 1:
        for i in range(0, len(wear)):
            time_current = time[i]
            valid_current = wear[i] > 0 and chg[i] == 0 and dc[i] < 65000
            if valid_current:
                if valid_last:
                    valid_count += (time_current - time_last).total_seconds() / 60
                    index_buffer.append(i)
                else:
                    valid_count, invalid_count = 0, 0
                    index_buffer=[i]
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


def get_valid_ahi(ppg_config_0):
    ppg_config_0_7 = []
    ppg_config_0_5 = []
    for ppg in ppg_config_0:
        if pd.isna(ppg):
            ppg_config_0_7.append(0)
            ppg_config_0_5.append(0)
            continue
        ppg = int(ppg)
        ppg_config_0_bin = format(ppg, 'b')
        while len(ppg_config_0_bin) < 8:
            ppg_config_0_bin = '0' + ppg_config_0_bin
        ppg_config_0_7.append(int(ppg_config_0_bin[0]))
        ppg_config_0_5.append(int(ppg_config_0_bin[2]))
    return ppg_config_0_7, ppg_config_0_5


spo2_cal = lambda x: int(100 - (x - 0.7) / (2 - 0.7) * 15) if int(100 - (x - 0.7) / (2 - 0.7) * 15) < 100 and int(
            100 - (x - 0.7) / (2 - 0.7) * 15) > 85 else 99 if x != 0 and int(100 - (x - 0.7) / (2 - 0.7) * 15) > 100 else 0

def get_Spo2(array_r, generation_code = 1, fw_data_version = 0):
    
    if generation_code == 2 and fw_data_version>=52:
        spo2 = [float(max(0, min(100, r * 100 / 5 + 60))) for r in array_r]
    else:
        spo2 = [float(spo2_cal(r)) for r in array_r]
        
    return spo2
        
def create_act_mlc_list(act_mlc_list_per_interval, actual_interval_min, interval_time=5):
    """
    Create act_mlc list from act_mlc list by devide each act_mlc every minutes.
    args:
        act_mlc_list_per_interval: list of str
        interval_time: int, interval time in minutes
    returns:
        act_mlc_list: list of list of str
    examples:
    >>> act_mlc_list_per_interval = ['01020304013']
    >>> create_act_mlc_list(act_mlc_list_per_interval, interval_time=5)
    [['01', '02', '03', '04', '13']]
    >>> act_mlc_list_per_interval = ['0100030400']
    >>> create_act_mlc_list(act_mlc_list_per_interval, interval_time=5)
    [['01', '00', '03', '04', '00']]
    """
    # devide each act_mlc every minutes
    act_mlc_list = []
    for act_mlc in act_mlc_list_per_interval:
        act_mlc_str = str(act_mlc)
        # Pad with leading zeros if necessary
        if actual_interval_min > interval_time:
            total_length = actual_interval_min * 2
        else:
            total_length = interval_time * 2
        act_mlc_str = str(act_mlc_str.zfill(total_length))
        # Split into chunks of 2 characters
        act_mlc_split = [act_mlc_str[i:i+2] for i in range(0, total_length, 2)]
        act_mlc_list.append(act_mlc_split)
    return act_mlc_list

def process_activity_codes(time_list, act_mic_list, actual_interval_min=5, interval_time=None):
    """
    Process activity codes by aggregating per interval_time minutes.
    args:
        time_list: list of datetime
        act_mic_list: list of int
        interval_time: int, interval time in minutes
    returns:
        output: list of str
    examples:
    >>> time = [pd.Timestamp("2025-09-25 18:40:00+0900"), pd.Timestamp("2025-09-25 18:41:00+0900"), 
    ...         pd.Timestamp("2025-09-25 18:42:00+0900"), pd.Timestamp("2025-09-25 18:43:00+0900"), 
    ...         pd.Timestamp("2025-09-25 18:44:00+0900")]
    >>> act_mic = [1, 2, 3, 4, 13]
    >>> process_activity_codes(time, act_mic, interval_time=5)
    ['01020304013']
    >>> time = [pd.Timestamp("2025-09-25 18:40:00+0900"), pd.Timestamp("2025-09-25 18:42:00+0900"), 
    ...         pd.Timestamp("2025-09-25 18:43:00+0900")]
    >>> act_mic = [1, 3, 4]
    >>> process_activity_codes(time, act_mic, interval_time=5)
    ['0100030400']
    """
    Processes a list of activity microcodes (act_mic) and splits each entry into a list of activity major location codes (act_mlc) based on the specified interval time.
    
    Each act_mic entry is expected to be a numeric code where every two digits represent an activity code for a time interval. The function pads entries with leading zeros if necessary to ensure the correct length, then splits them into two-digit codes.
    
    Parameters
    ----------
    act_mic : list
        A list of activity microcode entries. Each entry can be an integer or a string representing a sequence of activity codes.
    interval_time : int, optional
        The number of intervals to split each act_mic entry into. Default is 5.
    Returns
    -------
    list of list of str
        A list where each element is a list of two-digit strings representing activity codes for each interval.
    Raises
    ------
    ValueError
        If interval_time is not a positive integer.
        If act_mic is not a list.
    Examples
    --------
    >>> create_act_mlc_list([101010101, 101010101, 401010101], interval_time=5)
    [['01', '01', '01', '01', '01'],
     ['01', '01', '01', '01', '01'],
     ['04', '01', '01', '01', '01']]
    >>> create_act_mlc_list([101010101, 101010101, 401010101], interval_time=3)
    [['01', '01', '01'], ['01', '01', '01'], ['01', '01', '01']]
    >>> create_act_mlc_list([6900070000, 1, 14, 69, 7, 0], interval_time=1)
    [['00'], ['01'], ['14'], ['69'], ['07'], ['00']]
    """    
    # Check interval_time is int and > 0
    if not isinstance(interval_time, int) or interval_time <= 0:
        raise ValueError("interval_time must be a positive integer")

    # Check act_mic is a list
    if not isinstance(act_mic, list):
        raise ValueError("act_mic must be a list")

    final_act = []
    output_act = ["00"] * interval_time
    for i in range(len(act_mic)):
        if pd.isna(act_mic[i]):
            act_mic[i] = output_act
            continue
        # extract valid value from act_mic[i], need pad zero to left to make sure length is even
       
        # Pad zeros to left to make sure length is 2*interval_time
        desired_length = interval_time * 2
        current_act = str(int(act_mic[i])).zfill(desired_length)

        # seperate each 2 digit to a list
        total_length = len(current_act)
        valid_act_mlc =  current_act[total_length - desired_length : total_length]
        output_act = [valid_act_mlc[j:j+2] for j in range(0, len(valid_act_mlc), 2)]
        
        # save to output list
        final_act.append(output_act)
    return final_act
