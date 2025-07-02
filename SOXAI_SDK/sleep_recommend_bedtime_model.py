# ------------------------------------------------------------------------------
# Author: Sabrina C. Crepaldi
# Date: June 2025 (last update)
# Description: Functions for bedtime and wakeup time recommendation implementation
# License: MIT License
# Copyright (c) 2025 Sabrina C. Crepaldi
# ------------------------------------------------------------------------------

import os
import holidays
import numpy as np
import pandas as pd
from prophet import Prophet
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from .util.location_functions import get_location_from_coordinates, get_sun_patterns


def holidays_func_by_location(df_dp: pd.DataFrame, country: str = 'JP', province: str = None) -> list:
    '''
    Generates a list of holiday data for the year(s) of user data based on location which may affect user habits.
    
    Args:
        df_dp (pd.DataFrame): The dataframe containing the user's daily prod data.
        country (str): The country location of the user.
        province (str): The location of the user inside their country.
    
    Returns:
        holiday_dates(list): A list of the holidays spanning the dates of the collected user data.
    '''
    try:
        earliest_year = df_dp['_time'].iloc[0].year
        latest_year = df_dp['_time'].iloc[-1].year
        years = list(set([earliest_year, latest_year]))
        holiday_dates = []
        for year in years:
            region_holidays = holidays.country_holidays(country, subdiv=province, years=year)
            holiday_dates += list(region_holidays.keys())
    except:
        return [] # Error prevention 
    return holiday_dates


def sleep_duration_recommendation(age: int = 40) -> tuple:
    '''The recommended sleep duration for a user based on their age.

    Arguments:
        age (int): The user's age.

    Returns:
        recommendation (tuple) : The recommended range of sleep duration based on the user's age.
    '''

    if age < 0:
        return "Invalid age. Age must be a non-negative number."
    elif age <= 3 / 12:  # Newborns (0-3 months)
        return (14, 17)
    elif age <= 1:  # Infants (4-11 months)
        return (12, 15)
    elif age <= 2:  # Toddlers (1-2 years)
        return (11, 14)
    elif age <= 5:  # Preschoolers (3-5 years)
        return (10, 13)
    elif age <= 13:  # School-age children (6-13 years)
        return (9, 11)
    elif age <= 17:  # Teenagers (14-17 years)
        return (8, 10)
    elif age <= 25:  # Young adults (18-25 years)
        return (7, 9)
    elif age <= 64:  # Adults (26-64 years)
        return (7, 9)
    else:  # Older adults (65+ years)
        return (7, 8)
    
    
def Prophet_Prediction(df_original: pd.DataFrame, country_holidays: pd.DataFrame) -> float:
    '''
    Runs a Prophet model to get a prediction for a desired feature for one day into the future.
    
    Args:
        df_original (pd.DataFrame): A dataframe containing two columns that denote the date ('ds') and specified feature ['y'] to be predicted.
        country_holidays (list): A list of the holidays in the user's specified country.
    
    Returns:
        float: The forecasted parameter for one day into the future.
    '''
    
    m = Prophet(holidays = country_holidays)
    m.fit(df_original)
    future = m.make_future_dataframe(periods = 1) # defaut to 1 day ahead (today's prediction)
    forecast = m.predict(future)
    
    return forecast['yhat'].iloc[-1] 


def filter_sleep_habits(df_dp: pd.DataFrame, age_range: tuple) -> pd.DataFrame:
    '''
    Filters the user's data to find their best sleep habits.
    
    Args:
        df_dp (pd.DataFrame): The dataframe containing the user's daily prod data.
        age_range (tuple[int, int]): The range of recommended sleep duration in hours based on the user's age.
        
    Returns:
        df_stats (pd.DataFrame): A filtered dataframe that containes the user's best sleeping habits.
    
    '''
    
    # Filter
    df_best = df_dp[(df_dp['sleep_total_time_exclude_awake'] >= age_range[0] * 60) & (df_dp['sleep_total_time_exclude_awake'] <= age_range[1] * 60)]
    
    if len(df_best) == 0 : 
        return df_best
    
    # df_best = df_best[df_best['sleep_score'] >= 50]
    
    lim_sleep_score = max(df_best['sleep_score']) - 10
    lim_hr_min = min(df_best['health_hr_min']) + 5
    df_best = df_best[df_best['sleep_score'] >= lim_sleep_score]
    df_best = df_best[df_best['health_hr_min'] <= lim_hr_min].reset_index(drop = True)

    return df_best


def sleep_timing_mid(today: pd.Timestamp, age_range: tuple = (7, 9), north_latitude: float = 35.68, east_longitude: float = 139.76, tz: str = 'Asia/Tokyo') -> tuple[pd.Timestamp, int]:
    '''
    Finds the best sleep timing based on the night's midpoint when user data is unavailable.
    
    Args:
        today (pd.Timestamp)
        age_range (tuple[int, int]: The range of recommended sleep duration in hours based on the user's age.
        north_latitude (float): The latitude (North is positive, South is negative)
        east_longitude (float): The longitude (East is positive, West is negative)
        tz (str): The timezone.
    Returns:
        final_bedtime (pd.Timestamp): The bedtime calculated from the midpoint of the night.
        best_sleep_duration (int): The average sleep duration in minutes recommended for the user based on age.
    '''
    best_sleep_duration = np.mean(age_range) * 60
    
    if north_latitude:
        try:
            sunset, _ = get_sun_patterns(today - pd.to_timedelta(24, 'h'), north_latitude, east_longitude, tz)
            _, sunrise = get_sun_patterns(today, north_latitude, east_longitude, tz)
            
            
            
            
            
            midpoint_start = sunset + timedelta(seconds = (sunrise - sunset).total_seconds()/2)
        except: # In rare cases where the sunset patterns are unusual (Arctic, Antartica): # ValueError: Sun never reaches 6 degrees below the horizon, at this location.
            midpoint_start = today.replace(hour=0, minute=0)

    else: 
        midpoint_start = today
    
    midpoint_mid = midpoint_start + timedelta(hours = 1.5)
    mid_sleep = best_sleep_duration/2
    
    final_bedtime = midpoint_mid - pd.to_timedelta(mid_sleep, 'min')

    earliest_bedtime = 18 # In rare cases where the sunset patterns are unusual (Arctic, Antartica)
    if final_bedtime.hour < earliest_bedtime:
        final_bedtime = final_bedtime.replace(hour = earliest_bedtime, minute=0)
    
    return final_bedtime, best_sleep_duration


def plot_timeline(final_bedtime: pd.Timestamp, final_wakeup_early: pd.Timestamp, final_wakeup_late: pd.Timestamp, uid: str) -> None:
    '''
    Plots the timeline of the user's sleep for visualization.
    
    Args:
        final_bedtime (pd.Timestamp): The bedtime corresponding to the best user habits.
        final_wakeup_early (pd.Timestamp): The wakeup time based on the recommended sleep duration.
        final_wakeup_late (pd.Timestamp): The wakeup time based on the recommended sleep duration and sleep efficiency.
        uid (str): The user's uid to identify their figure.
        
    Returns:
        None
    '''
    
    # Prepare figure
    delay = (final_wakeup_late - final_wakeup_early).total_seconds()/60
    RSD = (final_wakeup_early - final_bedtime ).total_seconds()/60/60
    
    # Plot sleep duration
    fig, ax = plt.subplots(figsize=(10, 1.5))
    ax.barh(y=0, height=0.4,left=mdates.date2num(final_bedtime),
        width=(final_wakeup_early - final_bedtime).total_seconds() / 86400,
        color='skyblue', 
        label='Recommended sleep duration: ' + str(round(RSD, 1))+  ' hours' )

    # Plot wake delay
    ax.barh( y=0, height=0.4, left=mdates.date2num(final_wakeup_early),
        width=(final_wakeup_late - final_wakeup_early).total_seconds() / 86400,
        color='salmon', 
        label='Wake range: ' + str(round(delay)) +' min')

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.set_yticks([])
    ax.set_title('Recommended Sleep Timeline for User ' + str(uid))
    ax.legend(loc = 'upper left')
    plt.tight_layout()
    plt.show()
    

def get_recommended_sleep(df_dp: pd.DataFrame, age: int, north_latitude: float = 35.68, east_longitude: float = 139.76) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    '''
    Calculates the recommended bedtime, wakeup time, and predicted efficiency for tonight.
    
    Args:
        df_dp (pd.DataFrame): The dataframe containing the user's daily prod data.
        age (int): The user's age.
        north_latitude (float): The latitude (North is positive, South is negative)
        east_longitude (float): The longitude (East is positive, West is negative)

    Returns: 
        A dataframe containing the following
            'recommended_bedtime' (pd.Timestamp): The bedtime corresponding to the best user habits.
            'recommended_sleeptime' (int): The sleep duration in minutes corresponding to the best user habits.
            'recommended_wakeup_early' (pd.Timestamp): The wakeup time based on the recommended sleep duration.
            'recommended_wakeup_late' (pd.Timestamp): The wakeup time based on the recommended sleep duration and sleep efficiency.
    '''
    from .util.location_functions import coordinate_map
   
    if len(df_dp) == 0 :  # No data
        return None
    
    # (1) Format
    df_dp['_time'] = pd.to_datetime(df_dp['_time']).dt.date
    today = pd.to_datetime(df_dp['_time'].iloc[-1]) + pd.to_timedelta(24, 'h')
    age_range = sleep_duration_recommendation(age)
    utc_min = df_dp['utc_offset_mins'].iloc[-1]
    country, province, tz = get_location_from_coordinates(coordinate_map, north_latitude, east_longitude)
    # (2) Get holidays based on user location
    holidays_location = holidays_func_by_location(df_dp, country, province)
    country_holidays = pd.DataFrame({'holiday': country,'ds': pd.to_datetime(holidays_location), 'lower_window': 0,'upper_window': 1,})        
    
    # (3) Run Prophet for predictions
    # Model 1: Predicted bedtime for tonight
    
    flag = True
    try:
        df_bedtime = pd.DataFrame({'ds': df_dp['_time'], 'y': df_dp['sleep_start_time_offset_mins']})
        predicted_bedtime = Prophet_Prediction(df_bedtime, country_holidays)
    except:
        final_bedtime, best_sleep_duration = sleep_timing_mid(today, age_range, north_latitude, east_longitude, tz)
        flag = False
        
    try: 
        # Model 2: Predicted awakes for tonight (efficiency)
        df_efficiency = pd.DataFrame({'ds': df_dp['_time'], 'y': df_dp['sleep_awake_time']})
        predicted_efficiency_min = Prophet_Prediction(df_efficiency, country_holidays)
        predicted_efficiency_min = max(predicted_efficiency_min, 0)
    except:
        predicted_efficiency_min = 0
    
    # (4) Find the best sleep habits
    df_best = filter_sleep_habits(df_dp, age_range)
    if len(df_best) == 0 :
        final_bedtime, best_sleep_duration = sleep_timing_mid(today, age_range, north_latitude, east_longitude, tz)
        flag = False

    if flag : 
        df_best['bedtime_diff'] = abs(df_best['sleep_start_time_offset_mins'] - predicted_bedtime) 
        best_bedtime = df_best['sleep_start_time_offset_mins'].iloc[np.argmin(df_best['bedtime_diff'])]
        best_sleep_duration =  df_best['sleep_total_time_exclude_awake'].iloc[np.argmin(df_best['bedtime_diff'])]
        if best_bedtime < predicted_bedtime :
            final_bedtime = today + pd.to_timedelta(best_bedtime, 'min')
        else:
            final_bedtime = today + pd.to_timedelta(predicted_bedtime, 'min')
            
    # (5) Final results      
    predicted_sleep_duration = best_sleep_duration + predicted_efficiency_min
    final_wakeup_early = final_bedtime + pd.to_timedelta(best_sleep_duration, 'min')
    final_wakeup_late = final_bedtime + pd.to_timedelta(predicted_sleep_duration, 'min')
    
    if (final_wakeup_late -  final_bedtime).total_seconds()/60 > age_range[1] * 60 :
        final_wakeup_late = min(final_wakeup_early, final_bedtime + pd.to_timedelta(age_range[1] * 60, 'min'))
        
    # (6) Plots
    # plot_timeline(final_bedtime, final_wakeup_early, final_wakeup_late, uid)
    
    def convert_iso_format(time, utc_min = 540):
        from datetime import timedelta, timezone
        tz = timezone(timedelta(minutes=int(utc_min)))
        dt = pd.to_datetime(time.strftime('%Y-%m-%dT%H:%M'))
        dt = dt.replace(tzinfo=tz)
   
        return dt.isoformat()

    data_dicts = {'recommended_bedtime': convert_iso_format(final_bedtime, utc_min), 
               'recommended_sleeptime': int(best_sleep_duration), 
               'recommended_wakeup_early': convert_iso_format(final_wakeup_early, utc_min), 
               'recommended_wakeup_late' : convert_iso_format(final_wakeup_late, utc_min)}
    
    return data_dicts


if __name__ == "__main__":
    
    path_data = r'Bedtime and Sleep Time Recommendation\Implementation\User data'
    uids = os.listdir(path_data)
    
    # North, East
    location_coordinates = {'Tokyo': (35.68, 139.76),
                            'Montreal': (45.5019, -73.5674),
                            'Sydney': (-33.8688, 151.2093),
                            'London': (51.5072, 0.1276),
                            'Paris': (48.8575, 2.3514), 
                            'New York': (40.7128, -74.0060),
                            'Vancouver': (49.2827, -123.1207), 
                            'Johannesburg': (-26.2056, 28.0337)
                            }
    
    north_latitude, east_longitude = location_coordinates['Tokyo']
    
    results_df = pd.DataFrame()
    for k in range(0, len(uids)):
        
        uid = uids[k]
        
        # (1) User data
        path_folder = os.path.join(path_data, uid)
        path_dp = os.path.join(path_folder, 'daily_prod.csv')
        df_dp = pd.read_csv(path_dp)
        path_age = os.path.join(path_folder, 'age.csv')
        df_age = pd.read_csv(path_age)
        age = df_age['age'].iloc[0]
        
        result_uid = get_recommended_sleep(df_dp, age, 
                                           north_latitude, 
                                           east_longitude)
        for key in result_uid.keys():
            result_uid[key] = [result_uid[key]]
        result_df = pd.DataFrame(result_uid)
        result_df['uid'] = uid
        results_df = pd.concat([results_df, result_df], axis = 0).reset_index(drop = True)