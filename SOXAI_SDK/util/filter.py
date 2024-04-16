#Read first
#---------------------------------------------------------------------------
    # Updates: 
    # We now use
        # soxai_wakeup_data (dailyprod data for wakeup and bedtimes)
    # We can directly extract the wakeup and bedtimes (no calculations needed)
    # soxai_wakeup_data is used in addition to soxai_period_data and soxai_temp_data 
    # Search for 'NEW PART' to find the updated code sections below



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

def convert_time_from_offset(offset, time): # NEW PART
    ''' Using Daily Prod, we obtain the true bedtime and wakeup time
        based on the offset value.'''
    try:
        return time + timedelta(minutes = offset)
    except:
        pass
    return None

def make_groups(bedtimes, wakeuptimes, wakeup_temps):# NEW PART
    ''' This is an improved method to group data into days.
        Previously, we iterated through each date to classify it,
        now we use a bisection method to reduce computation.'''
    
    import bisect
    last_group_index = 0 
    group_numbers = list(range(0, len(bedtimes)))
    
    for i, row in wakeup_temps.iterrows():
        time = row['time']
        start_index = bisect.bisect_right(wakeuptimes, time, lo=last_group_index)
        end_index = bisect.bisect_right(bedtimes, time, lo=start_index)
        
        if start_index != end_index:
            group_number = group_numbers[start_index] 
            last_group_index = start_index
        else:
            group_number = None
    
        wakeup_temps.at[i, 'group'] = group_number

    group_numbers_used = list(wakeup_temps['group'].dropna().unique())
    
    final_groups = group_numbers_used.copy()
    for i in range(len(group_numbers)):
        if group_numbers[i] not in group_numbers_used:
            final_groups.insert(i, np.nan)
    return final_groups

def wakeup_temp(cycle_temp, cycle_wakeup):
    '''The name is slightly misleading, but it's the temperature during each night (sleep). 
        This function will extract 1 representative temperature per night (sleep) of data.'''
     
    ### # NEW PART {   
    # Start and end wakeup times (from daily prod)
    cycle_wakeup['sleep_start_time']  = cycle_wakeup.apply(lambda row: convert_time_from_offset(row['sleep_start_time_offset_mins'], row['_time']), axis=1)
    cycle_wakeup['sleep_end_time'] = cycle_wakeup.apply(lambda row: convert_time_from_offset(row['sleep_end_time_offset_mins'], row['_time']), axis=1)
    bedtimes, wakeuptimes = list(cycle_wakeup['sleep_start_time']), list(cycle_wakeup['sleep_end_time'] )
     
    # Format data
    cycle_temp = cycle_temp.rename(columns={'health_T':'temperature'})
    wakeup_temps = wearing_data_func(cycle_temp)
    wakeup_temps = wakeup_temps.dropna(subset=['temperature'])
    wakeup_temps = wakeup_temps.rename(columns={'_time':'time'}) #formatting
    wakeup_temps = utc_offset_mins(wakeup_temps) # apply offset
    
    final_groups = make_groups(bedtimes, wakeuptimes, wakeup_temps)
    
    # Remove data < 4 hours
    valid_groups = []
    for i in range(len(bedtimes)):
        sleep_duration = (wakeuptimes[i] - bedtimes[i]).total_seconds()
        if sleep_duration >= 4*60 *60:
            valid_groups.append(final_groups[i])           
    valid_groups = [int(v) for v in valid_groups if not np.isnan(v)]
    ### }
    
    data_filtered = wakeup_temps[wakeup_temps['group'].isin(valid_groups)]
    
    # Outlier will be a statistics instead of constant since raw data and transformed data are very different
    outlier = 1.8*statistics.stdev(data_filtered['temperature']) 

    # Keep only data under outlier
    mask = data_filtered.groupby('group')['temperature'].transform(lambda x: np.abs(stats.zscore(x)) <= outlier)
    data_filtered = data_filtered[mask]

    r_max = data_filtered.groupby('group')['temperature'].max().tolist()
    r_med = data_filtered.groupby('group')['temperature'].median().tolist()
    
    ### # NEW PART {
    data_dates = [wakeuptimes[i].date() for i in valid_groups]
    ###}
    
    # If duplicates still occur (from strange sleeping patterns)
    df_max = pd.DataFrame({'time': pd.to_datetime(data_dates), 'r': r_max})
    df_max = df_max.groupby('time', as_index=False)['r'].mean()
    df_med = pd.DataFrame({'time': pd.to_datetime(data_dates), 'r': r_med})
    df_med = df_med.groupby('time', as_index=False)['r'].mean()
    r_max = list(df_max['r']); r_med = list(df_med['r'])
    data_dates = list(df_max['time'])  # Bug fix ensure same length (df doesnt allow duplicates)
    
    df_max = temperature_df(r_max, data_dates)
    df_med = temperature_df(r_med, data_dates)
    
    return df_max, df_med


def temperature_df(r, mylist2):
    '''This function formats the temperature data in a data frame.'''
    d = {"date":mylist2, 'temp_value':r}
    df = pd.DataFrame(data=d)
    df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d %H:%M:%S')
    return df


def wearing_data_func(cycle_temp):
    '''Only keeps the data when the user wears the ring
        Valid data only if sleep_sleep > -1 and sleep_sleep != None.'''
        
    wearing_data = cycle_temp.copy()    
    indx = []
    for i in range(len(wearing_data)):
        if not (wearing_data['sleep_sleep'].iloc[i] > -1 and wearing_data['sleep_sleep'].iloc[i] != None) :
            indx.append(i)
    indx.reverse()
    wearing_data = wearing_data.drop(indx).reset_index(drop = True) 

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
