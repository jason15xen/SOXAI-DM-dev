
# Code
from .util.location_functions import get_location_from_coordinates
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.interpolate import interp1d
import math
import random
from prophet import Prophet
import holidays

def holidays_func_by_location(df: pd.DataFrame, country: str = 'JP', province: str = None) -> list:
    '''Generates a list of holiday data for the year(s) of user data based on location which may affect user habits.
    Args:
        df_dp (pd.DataFrame): The dataframe containing the user's daily prod data.
        country (str): The country location of the user.
        province (str): The location of the user inside their country.
    Returns:
        holiday_dates(list): A list of the holidays spanning the dates of the collected user data.
    '''
    try:
        earliest_year = df['day'].iloc[0].year
        latest_year = df['day'].iloc[-1].year
        years = list( set([earliest_year, latest_year]))
        holiday_dates = []
        for year in years:
            region_holidays = holidays.country_holidays(country, subdiv=province, years=year)
            holiday_dates += list(region_holidays.keys())
    except:
        return [] # Error prevention 
    return holiday_dates
def predict_readiness_today(df_score: pd.DataFrame, north_latitude: float = 35.68, east_longitude: float = 139.76): 
    '''Predict the readiness score for today.
        Arguments:
            df_score (pd.DataFrame): A dataframe of all readiness scores for the last 30-60 days.
            north_latitude (float): The latitude (North is positive, South is negative)
            east_longitude (float): The longitude (East is positive, West is negative)
        Returns:
            A prediction of the "Readiness score" for today.
    '''
    from .util.location_functions import coordinate_map
    df_score['day'] = pd.to_datetime(df_score['day']).dt.date 
    country, province, _ = get_location_from_coordinates(coordinate_map, north_latitude, east_longitude)
    # (1) Get holidays in that year (optional) - can be useful for modeling
    holidays = holidays_func_by_location(df_score, country, province)
    japanese_holidays = pd.DataFrame({'holiday': country,
                                      'ds': pd.to_datetime(holidays),
                                      'lower_window': 0,
                                      'upper_window': 1,})
    
    # (2) Prophet
    # Format
    df = df_score.rename(columns={'day': 'ds', 'readiness': 'y'})
    
    # Model
    m = Prophet(holidays=japanese_holidays)
    m.fit(df)
    future = m.make_future_dataframe(periods = 1) # 1 day ahead (today's prediction)
    forecast = m.predict(future)
    predicted_readiness_score = forecast['yhat'].iloc[-1]
    
    return predicted_readiness_score

def get_score(measurement: float, avg_measurement:float, deviation:float):
    '''Get a percentage score based on the average measurement
        and the allowable deviation in a probability distribution function.'''
    
    # Error prevention: Avoid division by zero
    deviation = max(deviation, 1*(10)**(-10))
    
    normal_dist = norm(loc=avg_measurement, scale=deviation)
    x_values = np.linspace(avg_measurement - deviation, avg_measurement + deviation, 1000)
    pdf_values = normal_dist.pdf(x_values)
    pdf_values_normalized = normalize_between_0_and_1(pdf_values)
    #plt.plot(x_values, pdf_values_normalized)
    pdf_interpolation = interp1d(x_values, pdf_values_normalized, kind='linear', fill_value=0.0, bounds_error=False)
    score = pdf_interpolation(measurement) * 100
    
    # Error prevention: No data
    if np.isnan(score): 
        score = 0
    else:
        score = max(1, score) 
    
    return score

def RHR_score_fn(RHR_avg: float, RHR_last:float, RHR_std: float):
    '''Computes RHR score. Compares your previous night's lowest HR against 
        your long-term average heart rate.
        # Guidelines:
        The RHR contributor score may decline if you have an RHR 
        that's 3-5 BPM higher or 10-15 BPM lower than your usual average.'''
        
    if RHR_last > RHR_avg: # less limit allowed
        RHR_score = get_score(RHR_last, RHR_avg, max(RHR_std*2, 5))
    else: # more limit allowed
        RHR_score = get_score(RHR_last, RHR_avg, max(RHR_std*4, 15))
    return RHR_score

def sleep_score_fn(sleep_avg: float, sleep_std: float, 
                   sleep_last: float, nap_today: float,
                   avg_percent = 75):
    '''Calculates the sleep score. 
    Compares your total sleep from the past 24 hours 
    (confirmed naps included) against the baseline. '''
    
    sleep_last += nap_today
    b = avg_percent / math.sqrt(sleep_avg)
    score = min(math.sqrt(sleep_last) * b, 100) 
    
    # Error prevention (no data)
    if np.isnan(score):
        score = 0    
    else: 
        score = max(1, score)
   
    return score

def sleep_balance_fn(sleep_avg_14: float, target_sleep = 8 * 60 * 60):
    '''Calculates the sleep balance score'''
    sleep_avg_14 = sleep_avg_14* 60 # units changed to seconds
    sleep_debt = target_sleep - sleep_avg_14
    
    # Error prevention (no data)
    if np.isnan(sleep_debt): 
        return 0
    if sleep_debt <= 0 :
         return 100
    else: 
        score = min(100, (1 - abs(target_sleep - sleep_avg_14)/target_sleep) * 100 )
        return max(1, score)
    
def regularity_fn(bedtime_avg: float, wakeup_avg: float, bedtime_last: float, 
                  wakeup_last: float, deviation = 180):
    '''Calculates the sleep regularity score'''
    
    bedtime_deviation = bedtime_avg -bedtime_last
    wakeup_time_deviation = wakeup_avg - wakeup_last
    avg_deviation = (bedtime_deviation + wakeup_time_deviation)/2 # minutes
    return get_score(avg_deviation, 0, deviation)


def activity_score_fn(fortnight_avg: float, fortnight_cals: float, 
                      historic_avg: float, historic_cals: float, 
                      step_goal = 10000, cal_goal = 300):
    '''Activity score accounting for steps and calories.'''

    # Set limits (anything above is automatically 100%)
    max_cal_limit = 3000 # cals
    max_step_limit = 25000 # steps
    
    # Step score
    step_score = activity_improvement_score(historic_avg, fortnight_avg, step_goal, max_step_limit)
    # Caloric score
    cal_score = activity_improvement_score(historic_cals, fortnight_cals, cal_goal, max_cal_limit)
    
    # Error prevention (no data)
    score = (cal_score + step_score)/2
    if np.isnan(score):
        score = 0
    else:
        score = max(1, score)

    return score

def activity_improvement_score(longterm_avg: float, recent_values: float, 
                               goal : int, max_limit: int):
    '''Calculates the step or calorie score based on a goal (daily recommendation)
        and previous longterm average. We also define a maximum limit, anything above
        that will give a score of 100.'''
    
    if recent_values >= max_limit: # if the steps or calories are above, give a 100 score
        return 100
    
    random.seed(42)
    if recent_values >= goal:
        base_score = 85  + random.random() # Base score for steps or calories above the goal
        if recent_values  >  longterm_avg : # an increase from the average
            score = ((recent_values - longterm_avg)/longterm_avg)* (100-base_score) + base_score
            return min(score, 100) # avoid returning scores over 100
        else: # decrease from average
            return base_score 
    else:
        base_score = 80 # Base score for steps or calories under the goal
        if recent_values > longterm_avg : # an increase from the average, but still less than step goal
            score = min(base_score, (( (1 - (recent_values - longterm_avg)/longterm_avg)* base_score) +  100*recent_values/goal) /2 )
            return max(score, 1)
        
        else: # Decrease from the average and less than step or calorie goal
            score = ( ((1 - (longterm_avg - recent_values)/longterm_avg)* base_score) +  100*recent_values/goal) /2
            return max(score, 1) 

def relax_score_fn(calories_burned_sequence: list) :
    '''The function to calculate the relaxation score, which is part of
        the balance contributor. This function promotes rest between days
        of high activity'''
        
    # Error prevention (no data)
    non_nan_values = [cal for cal in calories_burned_sequence if not np.isnan(cal)]
    non_same_values = np.unique(non_nan_values)
    if len(non_nan_values) <= 1 or len(non_same_values) <= 1:
        return np.nan
    
    max_calories = np.nanmax(calories_burned_sequence)
    rest_day_criteria = calculate_rest_day_criteria(max_calories)
    expected_rest_day_interval = 5
    
    rest_needed = round(len(calories_burned_sequence)/expected_rest_day_interval )
    
    # Error prevention (no data)
    if not rest_needed: # Shouldn't occur is len(calories_burned_sequence) is 14 or 30
        return np.nan
    
    # Rest days and local maximum in calories burned
    rest_days = [i for i in range(len(calories_burned_sequence)) if calories_burned_sequence[i] <= rest_day_criteria]
    spread_days = [0] + rest_days + [len(calories_burned_sequence) - 1]
    spread = [i for i in np.diff(spread_days) if i > expected_rest_day_interval]
    
    rest_achieved = min(1, len(rest_days)/rest_needed)
    spread_adjustment = max(0, min(1, (rest_needed-len(spread))/rest_needed))

    # Rest score
    rest_score = (rest_achieved * 0.5 + 0.5 * spread_adjustment) * 100
    rest_score = max(rest_score, 1)
    return min(rest_score, 100)

def balance_score_fn(fortnight_steps_avg: float, fortnight_cals_avg: float,
                     steps_avg: float, cals_avg: float, 
                     fortnight_cal_intensity,
                     step_goal=10000, cal_goal = 300):
    '''This function combines the activity score and the relax score to ensure
        a good balance between activity and relaxing.'''
    
    # (1) Activity score
    activity_score = activity_score_fn(fortnight_steps_avg, fortnight_cals_avg, 
                      steps_avg, cals_avg,
                        step_goal, cal_goal)
    # (2) Relax score
    if isinstance(fortnight_cal_intensity, str):  # should be a list
        fortnight_cal_intensity = eval(fortnight_cal_intensity)
    relax_score = relax_score_fn(fortnight_cal_intensity)
    
    # Error prevention (no data)
    if np.isnan(relax_score) or np.isnan(activity_score):
        return 0
    balance_score = (activity_score + relax_score)/2
    return  max(1, balance_score)

def recovery_score_fn(df_last: pd.DataFrame):
    '''The Recovery index is the amount of time you’ve slept 
    after your resting heart rate (RHR) stabilizes during the night. 
    Heart rate stabilization means your RHR is consistently within 
    three beats per minute (BPM) of the night's lowest heart rate".

    Having six hours of sleep, or more,  
    after your heart rate reaches its lowest point will lead to a 
    boost in your Readiness Score, so it is beneficial for your 
    RHR to reach its lowest point within the first half of the night"'''
    
    if df_last['health_hr_mean'].isna().all():
        return 0
    needed_recovery = 6 * 60 * 60 # in seconds (defined by Oura)
    
    HR_df = df_last[['_time','health_hr_mean']].copy()
    HR_df = HR_df.dropna()

    min_index, stable_time = stabilize_time(HR_df) # in seconds
    recovery_time = (HR_df['_time'].iloc[-1] - HR_df['_time'].iloc[min_index]).total_seconds() # in seconds
    
    if recovery_time > needed_recovery :
        return 100
    else:
        score =  max(1, (1 - abs(needed_recovery - recovery_time - stable_time) / needed_recovery)*100)
        return min(score, 100)


def stabilize_time(HR_df: pd.DataFrame):
    '''Determines the length of time that the heart rate stabilized
        between min +/- 3 bpm during sleep.'''
        
    lst = list(HR_df['health_hr_mean'])
    min_index = lst.index(min(lst))
    search_range = 3

    up_index = min_index
    down_index = min_index

    # Search upwards
    while up_index > 0 and abs(lst[min_index] - lst[up_index - 1]) <= search_range:
        up_index -= 1

    # Search downwards
    while down_index < len(lst) - 1 and abs(lst[down_index + 1] - lst[min_index]) <= search_range:
        down_index += 1

    stable_time = (HR_df['_time'].iloc[down_index] - HR_df['_time'].iloc[up_index]).total_seconds()

    return min_index, stable_time

def normalize_between_0_and_1(values: list):
    '''Normalize values between 0 and 1'''
    min_value = np.min(values)
    max_value = np.max(values)
    normalized_values = (values - min_value) / (max_value - min_value)
    return normalized_values

    
def spread_intensity(spread_ranges: list, rest_day: int):
    '''Define workout intensity based on calories burned.'''
    for i, spread_range in enumerate(spread_ranges):
        if i == len(spread_ranges) - 1 or (spread_range <= rest_day < spread_ranges[i + 1]):
            return i + 1 
    
def calculate_rest_day_criteria(max_calories: float):
    a, b =  (-0.0017241379310344827, 85.17241379310344)
    rest_day_criteria = (max_calories*a + b)/100
    rest_day_criteria = max(rest_day_criteria, 0.80)
    return rest_day_criteria * max_calories


def utc_offset(df: pd.DataFrame):
    '''Convert to local time based on utc value.'''
    df['_time'] = pd.to_datetime( df['_time'], format='%Y-%m-%d %H:%M:%S%z')
    
    df['utc_offset_mins'] = pd.to_timedelta(df['utc_offset_mins'], unit='m')
    df['_time'] = pd.to_datetime(df['_time']) + df['utc_offset_mins']
    
    df = df.drop(['utc_offset_mins'], axis = 1)
    
    return df

def today_df_fn(df_dd: pd.DataFrame, wakeup_today: pd.Timestamp, bedtime_today: pd.Timestamp) :
    '''Get today's daily detail df using today's bedtime
        and wakeup time'''
    
    df_today = df_dd[df_dd['_time'] >= bedtime_today]
    df_today = df_today[df_today['_time'] <= wakeup_today].reset_index(drop = True)
    return df_today

def weighted_stats(data: list):
    '''Weighted mean and standard deviation for a list, where recent data weights more than earlier data.
        We use an exponential decay function, where recent data weighs more than past data.'''
    
    clean_data = [x for x in data if not np.isnan(x)]
    n = len(clean_data)
    weights = [i / n for i in range(1, n + 1)]  # Linear decay weights
    weighted_sum = sum(x * w for x, w in zip(clean_data, weights))
    total_weight = sum(weights)
    weighted_mean = weighted_sum / total_weight
    
    sum_squared_diff = sum(w * (x - weighted_mean)**2 for x, w 
                           in zip(clean_data, weights))
    weighted_std = np.sqrt(sum_squared_diff / total_weight)

    return weighted_mean, weighted_std



# Test
if __name__ == "__main__":
    
    import os
    from datetime import timedelta
    
    path = r'C:\..\userdata'
    for folder in os.listdir(path):
        break
        # To save results for analysis
        results = {'day': [],
                   'rhr':[],
                   'hrv':[],
                   'temp':[],
                   'rec': [],
                   'sleep': [],
                   'sleep balance':[],
                   'reg': [],
                   'activity':[],
                   'balance':[],
                   'readiness': []}
        
        # Import each df
        daily_df_14days = pd.DataFrame(pd.read_csv(os.path.join(path, folder, 'df14.csv')))
        daily_df_30days = pd.DataFrame(pd.read_csv(os.path.join(path, folder, 'df30.csv')))
        daily_df_today = pd.DataFrame(pd.read_csv(os.path.join(path, folder, 'dftoday.csv')))
        
        # Import Daily Detail (for recovery contributor)
        df_dd = pd.read_csv(os.path.join(path, folder, 'dailydetail.csv'), header=0) 
        df_dd['_time'] = pd.to_datetime( df_dd['_time'], format='%Y-%m-%d %H:%M:%S%z')
        columns_to_keep = ['_time', 'health_hr_mean','utc_offset_mins']
        df_dd = df_dd[columns_to_keep]
        df_dd = utc_offset(df_dd)
        

        for row in range(len(daily_df_14days)):
            today = daily_df_today['_time'].iloc[row]
            
            # (1) RHR contributor
            RHR_avg = daily_df_30days['weighted_mean_sleep_hr_mean'].iloc[row]
            RHR_std = daily_df_30days['weighted_std_sleep_hr_mean'].iloc[row]
            RHR_last = daily_df_today['sleep_hr_mean'].iloc[row]
            RHR_score = RHR_score_fn(RHR_avg, RHR_last, RHR_std)

            # (2) HRV Balance Contributor
            HRV_avg = daily_df_30days['weighted_mean_sleep_hrv_mean'].iloc[row]
            HRV_std = daily_df_30days['weighted_std_sleep_hrv_mean'].iloc[row]
            HRV_last = daily_df_14days['weighted_mean_sleep_hrv_mean'].iloc[row]
            HRV_score = get_score(HRV_last, HRV_avg, HRV_std)

            # (3) Temperature Contributor
            temp_avg = daily_df_30days['weighted_mean_health_temperature_min'].iloc[row]
            temp_std = daily_df_30days['weighted_std_health_temperature_min'].iloc[row]
            temp_last = daily_df_today['health_temperature_min'].iloc[row]
            temp_score = get_score(temp_last, temp_avg, 2.0) # 2.0 degree deviation
            
            # (4) Recovery Contributor
            wakeup_today = (pd.to_datetime(daily_df_today['_time'].iloc[row]) + timedelta(minutes = int(daily_df_today['sleep_end_time_offset_mins'].iloc[row]  ))  )
            bedtime_today = (pd.to_datetime(daily_df_today['_time'].iloc[row]) + timedelta(minutes = int( daily_df_today['sleep_start_time_offset_mins'].iloc[row])))
            df_last = today_df_fn(df_dd, wakeup_today, bedtime_today)
            recovery_score = recovery_score_fn(df_last)
            
            # (5) Sleep Contributor
            sleep_avg = daily_df_30days['weighted_mean_sleep_total_time_true'].iloc[row]
            sleep_std = daily_df_30days['weighted_std_sleep_total_time_true'].iloc[row]
            nap_last = daily_df_today['sleep_nap_time'].iloc[row]
            sleep_last = daily_df_today['sleep_total_time_true'].iloc[row] 
            sleep_score = sleep_score_fn(sleep_avg, sleep_std,sleep_last, nap_last)
            
            # (6) Sleep Balance Contributor
            sleep_avg = daily_df_14days['weighted_mean_sleep_total_time_true'].iloc[row]
            target_sleep = 8*60*60
            sleep_balance_score = sleep_balance_fn(sleep_avg, target_sleep = 8 * 60 * 60)
            
            # (7) Sleep Regularity Score
            bedtime_avg = daily_df_14days['mean_sleep_start_time_offset_mins'].iloc[row]
            wakeup_avg = daily_df_14days['mean_sleep_end_time_offset_mins'].iloc[row]
            bedtime_last = daily_df_today['sleep_start_time_offset_mins'].iloc[row]
            wakeup_last = daily_df_today['sleep_end_time_offset_mins' ].iloc[row]
            regularity_score = regularity_fn(bedtime_avg, wakeup_avg, bedtime_last, wakeup_last )
            
            # (8) Previous Day Activity Contributor
            steps_last = daily_df_today['activity_steps'].iloc[row]
            cals_last = daily_df_today['activity_calories'].iloc[row]
            steps_avg = daily_df_30days['mean_activity_steps'].iloc[row]
            cals_avg = daily_df_30days['mean_activity_calories'].iloc[row]
            step_goal = 10000
            cal_goal = 300
            activity_score = activity_score_fn(steps_last, cals_last,
                             steps_avg, cals_avg,
                                   step_goal, cal_goal)
            
            # (9) Activity Balance Contributor
            fortnight_steps_avg = daily_df_14days['mean_activity_steps'].iloc[row]
            fortnight_cals_avg = daily_df_14days['mean_activity_calories'].iloc[row]
            fortnight_cal_intensity = daily_df_14days['cal_record'].iloc[row]
            step_goal=10000
            cal_goal = 300
            balance_score = balance_score_fn(fortnight_steps_avg, fortnight_cals_avg,steps_avg, cals_avg, fortnight_cal_intensity, step_goal, cal_goal)


            # Readiness Score
            readiness_score =  np.nanmean([i for i in [RHR_score, HRV_score, temp_score, recovery_score, sleep_score, 
                                           sleep_balance_score, regularity_score, activity_score, balance_score] if i!= 0])
            
            # Save results for analysis
            results['day'].append(today)
            results['rhr'].append(RHR_score)
            results['hrv'].append(HRV_score)
            results['temp'].append(temp_score)
            results['rec'].append(recovery_score)
            results['sleep'].append(sleep_score)
            results['sleep balance'].append(sleep_balance_score)
            results['reg'].append(regularity_score)
            results['activity'].append(activity_score)
            results['balance'].append(balance_score)
            results['readiness'].append(readiness_score)

        results = pd.DataFrame(results)  
        results.to_csv(os.path.join(path, folder, 'scores.csv'))
        
        # How to predict readiness for current day:
        path = r'C:\...\prophet data'; file = 'uid.csv'
        df_score = pd.read_csv(os.path.join(path, file))
        df_score = df_score[['Day', 'Readiness score']]
        df_score = df_score.rename(columns = {'Day':'day', 
                                              'Readiness score': 'readiness'}) # to match the names used in influxdb
        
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
        predicted_readiness_score = predict_readiness_today(df_score, north_latitude, east_longitude)