import pandas as pd
import numpy as np
from .time import utc_offset_mins
import statistics
from scipy import stats
from datetime import timedelta

def filter_valid(features):
    df = pd.DataFrame(features)
    # fill nan into columns except time column
    df.loc[df['valid'] == 0, df.columns != 'time'] = np.NaN
    return df.to_dict('list')


def filter_to_5_10_15min(value):
    try:
        value = int(value)
        if value < 5:
            return 15
        elif value >= 5 and value < 10:
            return 5
        elif value >= 10 and value < 15:
            return 10
        else:
            return 15
    except:
        return 15


def wakeup_temp(soxai_temp_data):
    '''The name is slightly misleading, but it's the temperature during each night (sleep). '''

    # Format data
    soxai_temp_data = soxai_temp_data.rename(columns={'health_T':'temperature'})
    wakeup_temps = soxai_temp_data.dropna(subset=['temperature'])
    wakeup_temps = wakeup_temps.rename(columns={'_time':'time'}) #formatting
    wakeup_temps = utc_offset_mins(wakeup_temps)
    
    # Calculate the time difference between consecutive entries in minutes
    time_diff = wakeup_temps['time'].diff().dt.total_seconds() / 60
    wakeup_temps['group'] = (time_diff > 60).cumsum()
    
    # Remove data < 4 hours
    sleep_duration = wakeup_temps.groupby('group')['group'].count() * 5
    data_filtered = wakeup_temps[wakeup_temps['group'].isin(sleep_duration[sleep_duration >= 240].index)]
    group_dates = data_filtered[['time', 'group']].copy() # keep dates before outlier removal
    
    # Outlier will be a statistics instead of constant since raw data and transformed data are very different
    outlier = 1.8*statistics.stdev(wakeup_temps['temperature']) 

    # Keep only data under outlier
    mask = data_filtered.groupby('group')['temperature'].transform(lambda x: np.abs(stats.zscore(x)) <= outlier)
    data_filtered = data_filtered[mask]

    r_max = data_filtered.groupby('group')['temperature'].max().tolist()
    r_med = data_filtered.groupby('group')['temperature'].median().tolist()

    # To avoid having the same date 2x, remove time and change to sleep day order
    # This is to avoid problems if someone goes to bed at 1 am and then 11 pm on the same day
    group_dates = group_dates.groupby('group')['time'].first().reset_index()
    start_times = []
    for bedtime in group_dates['time']: # We set the bedtime limit to 6 am
        start_times.append((bedtime - pd.Timedelta(hours=(bedtime.hour % 6) + 6)).date() )
    start_times = [i + timedelta(1) for i in start_times] # wakeup time = bedtime + 1 day
    # If duplicates still occur (from strange sleeping patterns)
    df_max = pd.DataFrame({'time': pd.to_datetime(start_times), 'r': r_max})
    df_max = df_max.groupby('time', as_index=False)['r'].mean()
    df_med = pd.DataFrame({'time': pd.to_datetime(start_times), 'r': r_med})
    df_med = df_med.groupby('time', as_index=False)['r'].mean()
    r_max = list(df_max['r']); r_med = list(df_med['r'])
    start_times = list(df_max['time'])
    df_max = temperature_df(r_max, start_times)
    df_med = temperature_df(r_med, start_times)
    
    return df_max, df_med


def temperature_df(r, mylist2):
    '''This function formats the temperature data in a data frame.'''
    d = {"date":mylist2, 'temp_value':r}
    df = pd.DataFrame(data=d)
    df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d %H:%M:%S')
    return df


def wearing_data_func(soxai_temp_data):
    '''Only keeps the data when the user wears the ring
        Valid data only if sleep_sleep > -1 and sleep_sleep != None.'''
        
    wearing_data = soxai_temp_data.copy()    
    indx = []
    for i in range(len(wearing_data)):
        if not (wearing_data['sleep_sleep'].iloc[i] > -1 and wearing_data['sleep_sleep'].iloc[i] != None) :
            indx.append(i)
    indx.reverse()
    wearing_data = wearing_data.drop(indx).reset_index()

    return wearing_data


def my_data(Temperature_seq):
    '''Removes 1NA from list (when there is no user input), but preserves indices for list calculations.'''
    import math
    a = [];ind = [];
    for x in range(len(Temperature_seq)):
        if isinstance(Temperature_seq[x], float) and not math.isnan(Temperature_seq[x]):
            a.append(Temperature_seq[x])
        elif isinstance(Temperature_seq[x], str) and Temperature_seq[x] != "1NA":
            a.append(Temperature_seq[x])
        else: ind.append(x)

    return a,ind


def my_find(l, x):
    'Finds the index of ovulation, returns 0 if no ovulation'
    if x in l:
        return l.index(x)
    else:
        return 0
