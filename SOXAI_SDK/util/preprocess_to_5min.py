import numpy as np
import pandas as pd

def process_time_to_5min(dict_features:dict):
    len_list = len(dict_features['time'])
    for k in dict_features.keys():
        if len(dict_features[k])<len_list:
            dict_features[k] = dict_features[k] + [dict_features[k][-1]] * (len_list-len(dict_features[k]))
    if len(dict_features['time'])==0:
        return dict_features
    df = pd.DataFrame(dict_features)
    df['time'] = df['time'].apply(lambda x: pd.to_datetime(x))
    df['exists'] = df['time'].apply(lambda x: 1)
    # set 'timestamp' as index
    df.set_index('time', inplace=True)
    # make the data into 5-min window
    df_5min = df.resample('5min', origin='epoch').apply(process_each_feature)
    df_5min = df_5min.reset_index()
    df_5min = df_5min.drop(df_5min[df_5min['exists']==0].index).reset_index()
    dict_features_out = df_5min.to_dict(orient='list')
    return dict_features_out

def process_time_to_5min_interpolate(dict_features:dict):
    len_list = len(dict_features['time'])
    for k in dict_features.keys():
        if len(dict_features[k])<len_list:
            dict_features[k] = dict_features[k] + [dict_features[k][-1]] * (len_list-len(dict_features[k]))
    if len(dict_features['time'])==0:
        return dict_features
    df = pd.DataFrame(dict_features)
    df['time'] = df['time'].apply(lambda x: pd.to_datetime(x))
    df['exists'] = df['time'].apply(lambda x: 1)
    # set 'timestamp' as index
    df.set_index('time', inplace=True)
    # make the data into 5-min window
    df_5min = df.resample('5min', origin='epoch').apply(process_each_feature)
    df_5min['hr_mean'] = df_5min['hr_mean'].replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN, 0)
    df_5min['hrv_mean'] = df_5min['hrv_mean'].replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN, 0)
    df_5min['respirate_rate'] = df_5min['respirate_rate'].replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN, 0)
    # df_5min['respiration'] = df_5min['respiration'].replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN, 0)

    df_5min = df_5min.reset_index()
    dict_features_out = df_5min.to_dict(orient='list')
    return dict_features_out

def process_time(dict_features:dict, interval_time=5):
    len_list = len(dict_features['time'])
    for k in dict_features.keys():
        if len(dict_features[k])<len_list:
            dict_features[k] = dict_features[k] + [dict_features[k][-1]] * (len_list-len(dict_features[k]))
    if len(dict_features['time'])==0:
        return dict_features  
    df = pd.DataFrame(dict_features)
    df['time'] = df['time'].apply(lambda x: pd.to_datetime(x))
    # set 'timestamp' as index
    df.set_index('time', inplace=True)
    # make the data into interval-time window
    df_resample = df.resample(f"{interval_time}min", origin='epoch').apply(process_each_feature)
    df_resample = df_resample.reset_index()
    
    df_resample = df_resample[df_resample['time'].isin(df.index)].reset_index(drop=True)
    df_resample['sleep_f'] = df_resample['sleep_f'].clip(upper=interval_time)
    dict_features_out = df_resample.to_dict(orient='list')
    
    return dict_features_out


def avarage_of_valid_value(values):
    if len(values) == 0:
        return int(0)
    if np.all(values==0):
        return int(0)
    return np.mean(values[values != 0])

def first_value(values):
    if len(values) == 0:
        return 0
    return values[0]


def min_value(values):
    if len(values) == 0:
        return 0
    return np.min(values)

def max_value(values):
    if len(values) == 0:
        return 0
    return np.max(values)

def sum_of_all_value(values):
    if len(values) == 0:
        return int(0)
    return np.sum(values)

def conbine_act_mlc_value(values):
    if len(values) == 0:
        return ''
    str_list = [f"{int(v):02d}" for v in values if pd.notna(v)]
    conbine_str = "".join(str_list)
    return int(conbine_str) if conbine_str != '' else 0


def process_each_feature(df):
    if df.name in ('exists'):
        if len(df.values) == 0:
            return 0
    if df.name in ('time', 'ppg_config_0'):
        return first_value(df.values)
    if df.name in ('dc', 'hr', 'hrv', 'lf_hf', 'r', 'respirate_rate'):
        return avarage_of_valid_value(df.values)
    if df.name in ('steps', 'actI', 'sleep_f', 'ahi', 'zc'):
        return sum_of_all_value(df.values)
    if df.name in ('T'):
        return avarage_of_valid_value(df.values)
    if df.name in ('wearing'):
        return min_value(df.values)
    if df.name in ('chg'):
        return max_value(df.values)
    if df.name in ('act_mlc'):
        return conbine_act_mlc_value(df.values)
    return first_value(df.values)

sum_bits = lambda sleep_seq_window: min(sum(bit << i for i, bit in enumerate(sleep_seq_window)), 31)

def get_sleep_seq_FW28(features_ring_dict0: dict, time: list):
    '''
    Defines sleep_seq from sleep_f
    and zc sequences for sleep model.
    '''

    # Maintain sleep and zc sequences for sleep model
    initial_sleep_seq = pd.DataFrame({
                                        "time": pd.to_datetime(features_ring_dict0["time"]),
                                        'sleep_f': features_ring_dict0['sleep_f'],
                                        "zc": features_ring_dict0['zc']
                                        })
    
    time_window = 5 # default, fallback
    sleep_seq, sequence_zc = [], []
    for i in range(len(time)):
        start_time = time[i]
        if i < len(time) - 1:
            end_time = time[i + 1]
            df_mask = initial_sleep_seq[(initial_sleep_seq['time']>= start_time) & (initial_sleep_seq['time']<= end_time)].reset_index(drop = True)
            intervals_in_minutes = df_mask['time'].diff().dt.total_seconds().to_numpy() / 60.0
            time_window = np.nanmax(intervals_in_minutes) if np.nanmax(intervals_in_minutes) <= 1 else 5
            sleep_seq_window = list(df_mask["sleep_f"].iloc[:-1])
            zc_window = list(df_mask["zc"].iloc[:-1])
        else:
            df_mask = initial_sleep_seq[(initial_sleep_seq['time']>= start_time)].reset_index(drop = True)
            sleep_seq_window = list(df_mask["sleep_f"])
            zc_window = list(df_mask["zc"])
        
        if len(sleep_seq_window) == 0:
            sequence_zc.append([0])
            sleep_seq.append(0)
            continue
        
        if time_window <= 1:
            sequence_zc.append(zc_window)
            sleep_seq.append(sum_bits(sleep_seq_window))
        else:
            sequence_zc.append([sum(zc_window)])
            seq = [1] * sleep_seq_window[0] + [0] * (time_window - sleep_seq_window[0])
            sleep_seq.append(sum_bits(seq))
                
    return sleep_seq, sequence_zc

def get_sleep_seq_FW29(features_ring_dict0: dict, time: list):
    '''
    Defines sleep_seq and zc sequences for sleep model, needed when resampling
    when resampling or mixed data.
    '''
    
    if "sleep_seq" not in features_ring_dict0:
        return get_sleep_seq_FW28(features_ring_dict0, time)

    initial_sleep_seq = pd.DataFrame({
                                        "time": pd.to_datetime(features_ring_dict0["time"]),
                                        "sleep_seq": features_ring_dict0["sleep_seq"],
                                        "zc": features_ring_dict0['zc']
                                      })
    
    time_window = 5 # default, fallback
    sleep_seq, sequence_zc = [], []
    for i in range(len(time)):
        start_time = time[i]
        if i < len(time) - 1:
            end_time = time[i + 1]
            df_mask = initial_sleep_seq[(initial_sleep_seq['time']>= start_time) & (initial_sleep_seq['time']<= end_time)].reset_index(drop = True)
            intervals_in_minutes = df_mask['time'].diff().dt.total_seconds().to_numpy() / 60.0
            time_window = np.nanmax(intervals_in_minutes) if np.nanmax(intervals_in_minutes) <= 1 else 5
            sleep_seq_window = list(df_mask["sleep_seq"].iloc[:-1])
            zc_window = list(df_mask["zc"].iloc[:-1])
            
        else:
            df_mask = initial_sleep_seq[(initial_sleep_seq['time']>= start_time)].reset_index(drop = True)
            sleep_seq_window = list(df_mask["sleep_seq"])
            zc_window = list(df_mask["zc"])
        
        if len(sleep_seq_window) == 0:
            sequence_zc.append([0])
            sleep_seq.append(0)
            continue
        
        if time_window <= 1:
            sequence_zc.append(zc_window)
            sleep_seq.append(sum_bits(sleep_seq_window))

        else:
            sequence_zc.append([sum(zc_window)])
            sleep_seq.append(sleep_seq_window[0])
            
    return sleep_seq, sequence_zc