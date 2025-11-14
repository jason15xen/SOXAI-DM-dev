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

    # Avoid sampling over gaps in data
    t_orig = df.index.to_numpy()
    t_resample = df_resample['time'].to_numpy()
    idx_resample_pos = np.searchsorted(t_resample, t_orig)
    idx_resample_pos = np.clip(idx_resample_pos, 0, len(t_resample) - 1)
    gaps_min = df.index.to_series().diff().dt.total_seconds().to_numpy() / 60.0
    max_fill_gap = np.nanmin([np.nanmin(gaps_min), 5]) # maximum allowable data gap (fallback of 5 min)
    allowed = np.zeros(len(df_resample), dtype=bool)
    allowed[idx_resample_pos] = True  # always keep original bins
    for i in range(1, len(t_orig)):
        if not np.isnan(gaps_min[i]) and gaps_min[i] <= max_fill_gap:
            start, end = idx_resample_pos[i-1], idx_resample_pos[i]
            allowed[start:end+1] = True

    # Mask for disallowed (too-long gaps) 
    mask_disallowed = ~allowed
    df_resample = df_resample[~mask_disallowed].reset_index(drop=True)
    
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



