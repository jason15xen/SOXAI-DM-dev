import pandas as pd
import os
from scipy.stats import norm
from scipy.interpolate import interp1d
import numpy as np
from datetime import timedelta, datetime
from .util.location_functions import get_location_from_coordinates, get_sun_patterns


def get_score(measurement: float, avg_measurement: float, deviation: float):
    """Get a percentage score based on the average measurement
    and the allowable deviation in a probability distribution function.

    Arguments:
        measurement (float): the measurement of the user based on their data.
        avg_measurement (float): the average value of the PDF.
        deviation (float): the std of the PDF.

    Returns:
        score (float): the value of the measurement on the bell curve.
    """

    normal_dist = norm(loc=avg_measurement, scale=deviation)
    x_values = np.linspace(
        avg_measurement - deviation, avg_measurement + deviation, 1000
    )
    pdf_values = normal_dist.pdf(x_values)
    pdf_values_normalized = normalize_between_0_and_1(pdf_values)
    pdf_interpolation = interp1d(
        x_values,
        pdf_values_normalized,
        kind="linear",
        fill_value=0.0,
        bounds_error=False,
    )
    score = pdf_interpolation(measurement)

    return score * 100


def normalize_between_0_and_1(values: list):
    """Normalize values in a list between 0 and 1.

    Arguments:
        values(list): a list of values, can be integers or floats.

    Returns:
        normalized_values (list): the list of values normalized to the minimum and maximum of the list.
    """

    min_value = np.min(values)
    max_value = np.max(values)
    normalized_values = (values - min_value) / (max_value - min_value)
    return normalized_values


def sleep_measure(
    last_sleep: float, recent_debt: float, sleep_recommendation: tuple, age: int
):
    """Calculates the value of the sleep duration on the bell curve from the previous night.

    Arguments:
        last_sleep (float): the duration of the previous night's sleep
        recent_debt (float): the sleep debt of the week
        sleep_recommendation (tuple): the range of recommended sleep based on the user's age
        age (int): the user's age

    Returns:
        score (float): the value of the sleep duration on the bell curve.
    """

    if last_sleep <= 0:
        return None

    elif sleep_recommendation[0] <= last_sleep <= sleep_recommendation[1]:
        return 100
    elif sleep_recommendation[0] <= last_sleep - recent_debt <= sleep_recommendation[1]:
        return 100

    std = sleep_recommendation[1] - np.mean(sleep_recommendation)
    avg = np.mean(sleep_recommendation)
    if last_sleep < sleep_recommendation[0]:  # less tolerance
        if age < 65:
            return max(get_score(last_sleep, avg, 4 * std), 0)  # less tolerance
        else:
            return max(get_score(last_sleep, avg, 6 * std), 0)  # more tolerance

    else:
        lim_over = 50
        if age >= 65:
            return max(get_score(last_sleep, avg, 5 * std), lim_over)  # less tolerance
        else:
            return max(get_score(last_sleep, avg, 6 * std), lim_over)  # more tolerance

def sleep_duration_score(df: pd.DataFrame, age: int = 40):
    """Get the sleep duration score for the previous night.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.
        age (int): the user's age.

    Returns:
        score (float): the sleep duration score.
    """
    try:
        sleep_recommendation = sleep_duration_recommendation(age)
        last_sleep = (df["sleep_total_time_true"].iloc[0] - df["sleep_awake_time"].iloc[0]) / 60
        if "sleep_debt" in df.columns:
            recent_debt = -df["sleep_debt"].iloc[0]/60 # hours
        else:
            recent_debt = 0 
            
        duration_contributor = sleep_measure(last_sleep, recent_debt, sleep_recommendation, age)
        
        
        
        
        
        return [duration_contributor]
    except Exception as e:
        print(f"Error in sleep_duration_score: {e}")
        return [None]


def sleep_duration_recommendation(age: int = 40):
    """The recommended sleep duration based on age.

    Arguments:
        age (int): the user's age

    Returns:
        recommendation (tuple) : the recommended range of sleep duration based on the user's age
    """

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


def sleep_efficiency_score(df: pd.DataFrame):
    """Calculates the sleep efficiency score for recent days.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.

    Returns:
        efficiency (float): the sleep efficiency from the previous night.
    """
    try:
        nightly_wakeup = df["sleep_awake_time_include_latency"].iloc[0]
        sleep_time = df["sleep_total_time_include_latency"].iloc[0]
        if sleep_time == 0 : # Avoid zero-division error
            efficiency_contributor = None
        else:
            efficiency_contributor = (sleep_time - nightly_wakeup) / sleep_time * 100
        
        return [efficiency_contributor]
    except Exception as e:
        print(f"Error in sleep_efficiency_score: {e}")
        return [None]

def sleep_latency_score(df: pd.DataFrame):
    """Calculates the sleep latency score for the previous night.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.

    Returns: latency_contributor(float): the latency score from the previous night.
    """
    try:
        ideal_latency = (10, 20)
        latency = df["sleep_latency"].iloc[0]
        
        if latency <= 0:
            latency_contributor = None
            
        elif ideal_latency[0] <= latency <= ideal_latency[1]:
            latency_contributor = 100
        else:
            avg = np.mean(ideal_latency)
            if latency <= ideal_latency[0]:
                latency_contributor = get_score(latency, avg, 12)
            else:
                latency_contributor = get_score(latency, avg, 30)
            
        return [latency_contributor]
    except Exception as e:
        print(f"Error in sleep_latency_score: {e}")
        return [None]


def evaluate_timing(
    df: pd.Series, today: pd.Timestamp, midpoint_start: datetime, midpoint_end: datetime
):
    """Evaluates the sleep timing from the previous night
    based on nightly midpoints.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.
        today (pd.Timestamp): today's date.
        midpoint_start (datetime): the start of the midpoint window of the night
        midpoint_end (datetime): the end of the midpoint window of the night

    Returns:
        deviation(float): the deviation of the sleep timing for the previous night.
    """

    if df["sleep_total_time_include_latency"].iloc[0] == 0:
        return None
    else:
        sleep_start = today + timedelta(minutes=int(df["sleep_start_time_include_latency_offset_mins"].iloc[0]))
        sleep_end = today + timedelta(minutes=int(df["sleep_end_time_offset_mins"].iloc[0]))
        midpoint_sleep = sleep_start + timedelta(
            seconds=((sleep_end - sleep_start).total_seconds() / 2)
        )

        if midpoint_start <= midpoint_sleep <= midpoint_end:
            return 100
        elif midpoint_sleep < midpoint_start:
            dev = (midpoint_start - midpoint_sleep).total_seconds() / 60
            return get_score(dev, 0, 120)
        else:
            dev = (midpoint_sleep - midpoint_end).total_seconds() / 60
            return get_score(dev, 0, 100)


def sleep_timing_score(df: pd.DataFrame, north_latitude: float = 35.68, east_longitude: float = 139.76):
    """Calculates the sleep timing score for recent days.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.
        north_latitude (float): The latitude (North is positive, South is negative)
        east_longitude (float): The longitude (East is positive, West is negative)
    Returns:
        sleep_timings(list): a list of the sleep timing scores for recent days.
    """
    try:
        if north_latitude:
            from .util.location_functions import coordinate_map
            _, _, tz = get_location_from_coordinates(coordinate_map, north_latitude, east_longitude)
            
            
            
            today = pd.to_datetime(df["_time"].iloc[0]).replace(tzinfo=None)
            yesterday = (today - timedelta(days=1)).replace(tzinfo=None)
            
            sunset, _ = get_sun_patterns(yesterday, north_latitude, east_longitude, tz)
            _, sunrise = get_sun_patterns(today, north_latitude, east_longitude, tz)
            
            
            
            midpoint_start = (sunset + timedelta(
                    seconds=(sunrise - sunset).total_seconds() / 2
            )).replace(tzinfo=None, microsecond=0)
            midpoint_end = (midpoint_start + timedelta(hours=3)).replace(tzinfo=None, microsecond=0)
            
            sleep_timing = evaluate_timing(df, today, midpoint_start, midpoint_end)
              
        else:
            
            today = pd.to_datetime(df["_time"].iloc[0]).replace(tzinfo=None)
            midpoint_start = pd.to_datetime(df["_time"].iloc[0]).replace(
                tzinfo=None
            )
            midpoint_end = midpoint_start + timedelta(hours=3)
            
            
            sleep_timing = evaluate_timing(df, today, midpoint_start, midpoint_end)
        return [sleep_timing]
    except Exception as e:
        print(f"Error in sleep_timing_score: {e}")
        return [None]


def alert_score(df_dd: pd.DataFrame, df_raw: pd.DataFrame, alt_df: pd.DataFrame) -> list:
    """Calculates the user's alertness for recent days.
    Arguments:
        df_dd(pd.DataFrame): the daily detail dataframe of the user.
        df_raw (pd.DataFrame): the raw data dataframe of the user.
        alt_df (pd.DataFrame): the daily prod dataframe of the user for today and yesterday.
    Returns:
        alertness (list): the alertness contributors for recent days.
    """
    
    if len(alt_df) < 2: # no data from yesterday, only today
        return [None]
    if alt_df['sleep_total_time_include_latency'].iloc[1] - alt_df['sleep_awake_time_include_latency'].iloc[1] == 0:
        return [None]
    today = alt_df["_time"].iloc[1]
    yesterday = today - timedelta(days=1)
    
    if yesterday == alt_df["_time"].iloc[0] and not np.isnan(alt_df["sleep_end_time_offset_mins"].iloc[0]):
        wakeup = yesterday + timedelta(
            minutes=int(alt_df["sleep_end_time_offset_mins"].iloc[0]))
    else:
        wakeup = yesterday

    bedtime = today + timedelta(
            minutes=int(alt_df["sleep_start_time_include_latency_offset_mins"].iloc[1])
    )

    # Valid measurements
    df_dd_valid = df_dd[(df_dd['user_valid'] == 1) & (df_dd['user_wear'] == 1)]
    valid_dd = df_dd_valid[df_dd_valid["_time"] >= wakeup]
    valid_dd = valid_dd[valid_dd["_time"] <= bedtime]
    if len(valid_dd) == 0 :
        return [None]
    # Sleep_f measurements
    sub_df = df_raw[df_raw["_time"] >= wakeup]
    sub_df = sub_df[sub_df["_time"] <= bedtime]
    sub_df = sub_df[sub_df["_time"].isin(valid_dd["_time"])]
    if len(sub_df) == 0 :
        return [None]
    alertness = max(0, (4 - np.nanmean(sub_df["sleep_f"])) / 4 * 100) # Because we are taking the mean, the sampling rate of sleep_f does not matter
    alertness_contributor = min(100, alertness)
    return [alertness_contributor]
def nwaso_fn(df: pd.DataFrame, df_raw: pd.DataFrame) -> list:
    '''
    Calculates the number of separate wakeups in the night and gives a score.
    
    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user for the current day.
        df_raw (pd.DataFrame): the raw data dataframe of the user for the current day.

    Returns:
        NWASO (list): a list of a single NWASO score for the current day.
    '''
    
    today = df["_time"].iloc[0]
    wakeup = today + timedelta(
            minutes=int(df["sleep_end_time_offset_mins"].iloc[0]))
    bedtime = today + timedelta(
            minutes=int(df["sleep_start_time_include_latency_offset_mins"].iloc[0]))
    
    if bedtime == wakeup :
        return [None]
    
    # We must ensure that the data is sampled at 5 minutes since the value of sleep_f is compared to 5 for sleep (5 minute data)
    df_raw_5min = df_raw_processed_5_min(df_raw)
    
    sleep_df = df_raw_5min[df_raw_5min["_time"] > bedtime]
    sleep_df = sleep_df[sleep_df["_time"] < wakeup].reset_index(drop=True)
    
    if len(sleep_df[sleep_df['sleep_f'] == 5]) == 0 : # No sleep
        return [None]
    
    # Wakeups
    NWASO_idx = sleep_df.loc[sleep_df["sleep_f"] != 5].index.to_numpy()
    split_points = np.where(np.diff(NWASO_idx) != 1)[0] + 1
    wakeup_groups = np.split(NWASO_idx, split_points)
    wakeup_groups = [
            g for g in wakeup_groups if 0 not in g and len(sleep_df) - 1 not in g
            ]

    len_wakeups = [len(g) * 5 for g in wakeup_groups]  # minutes
    num_wakeups = max(0, len(wakeup_groups))

    # Component 1: Number of wakeups
    lim = 7  # for Otsuka-san
    comp1 = get_score(num_wakeups, 0, lim)

    # Component 2: Length of wakeups
    comp2 = get_score(sum(len_wakeups), 0, lim * 5)
    NWASO = (comp1 + comp2) / 2

    return [NWASO]

def df_raw_processed_5_min(df_raw: pd.DataFrame) -> pd.DataFrame:
    '''
    Resampled the df_raw to 5 minutes (if necessary).
    In some cases, the df_raw has a mix of data sampled for 1 and 5 minutes, which is inconsistent.
    
    Arguments:
        df_raw (pd.DataFrame): the raw data dataframe of the user.
        
    Returns:
        df_resampled (pd.DataFrame): the raw data resampled to 5 min
    '''
    
    # From preprocess_to_5min.py
    def sum_of_all_value(values): 
        return np.sum(values) if len(values) > 0 else 0

    def first_value(values):  # From preprocess_to_5min.py
        return values.iloc[0] if len(values) > 0 else 0
    
    df_raw_needed = df_raw[['_time', 'sleep_f']] # we only need the data in these two columns
    df_raw_needed['_5min_group'] = df_raw_needed['_time'].dt.floor('5T')
    df_resampled = df_raw_needed.groupby('_5min_group').agg({
            'sleep_f': sum_of_all_value, 
            '_time': first_value  
            }).reset_index(drop=False)
    df_resampled = df_resampled[['_time', 'sleep_f']]
    
    return df_resampled



def breathing_score(df: pd.DataFrame):
    """Calculates the AHI score of the user.
    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user for recent days.

    Returns:
        ahi_scores (list): a list of AHI scores for recent days.
    """
    try:
        ahi = df["sleep_ahi_max"].iloc[0]
        sleep_time = df["sleep_total_time_include_latency"].iloc[0]



        ahi_limit = 20  # everything over will be 0
        if ahi == -1 or sleep_time == 0 or np.isnan(sleep_time):
                return [None]
        elif ahi == 0:
                return [100]
        else:
            return [max((ahi_limit - ahi) / ahi_limit * 100, 0)]
    
    
    
    
    
    except Exception as e:
        print(f"Error in breathing_score: {e}")
        return [None]


def sleep_score_fn(
    df: pd.DataFrame,
    uid: str,
    duration_scores: list,
    efficiency_scores: list,
    latency_scores: list,
    timing_scores: list,
    alertness_scores: list,
    breathing_scores: list,
    nwaso_scores: list
):
    """Calculate sleep score as mean of all contributors.
    Arguments:
        duration_scores (list): list of TST scores for recent days.
        efficiency_scores (list): list of sleep efficiency scores for recent days.
        latency_scores (list): list of SOL scores for recent days.
        timing_scores (list): list of sleep timing scores for recent days.
        alertness_scores (list): list of alertness scores for recent days.
        breathing_scores (list): list of sleep apnea scores for recent days.
        nwaso_scores (list): list of NWASO scores for recent days.

    Returns:
        sleep_scores (list) : list of sleep scores (mean of all contributors) for recent days.
        df_results (pd.DataFrame): Dataframe of all contributors and scores for recent days.

    """

    def pad_or_trim_list(lst, target_length):
        if lst is None or not lst:
            return [0] * target_length
        return lst[:target_length] + [0] * (target_length - len(lst))

    target_length = len(df)

    duration_scores = pad_or_trim_list(duration_scores, target_length)
    efficiency_scores = pad_or_trim_list(efficiency_scores, target_length)
    latency_scores = pad_or_trim_list(latency_scores, target_length)
    timing_scores = pad_or_trim_list(timing_scores, target_length)
    alertness_scores = pad_or_trim_list(alertness_scores, target_length)
    breathing_scores = pad_or_trim_list(breathing_scores, target_length)
    nwaso_scores = pad_or_trim_list(nwaso_scores, target_length)
    # Create a DataFrame with all the scores
    df_results = pd.DataFrame(
        {
            "sleep_duration": duration_scores,
            "sleep_efficiency": efficiency_scores,
            "sleep_latency": latency_scores,
            "sleep_timing": timing_scores,
            "sleep_alertness": alertness_scores,
            "sleep_breathing": breathing_scores,
            "nwaso": nwaso_scores,
        }
    )
    # Added
    lim_over = 50
    # Case 1: No data
    if df_results["sleep_duration"].iloc[0] is None:
        sleep_score = None
    # Case 2: Sleep duration less than required (anything < 50)
    elif df_results["sleep_duration"].iloc[0] < lim_over : 
        sleep_score = compute_weighted_score(df_results.iloc[0, :])
    # Case 3: Sleep duration is normal
    else:
        sleep_score = df_results.iloc[0, :].astype(float).mean(skipna=True)
    df_results["sleep_score"] = sleep_score
    # Step 1: Modify contributor values
    df_results.replace(0, 1, inplace=True)  # If value is 0, change to 1
    df_results.fillna(0, inplace=True)  # If Null/NaN, change to 0
    # Add the '_time' and 'uid' columns
    df_results["_time"] = df["_time"].iloc[0]
    df_results["uid"] = uid
    # Reorder columns
    df_results = df_results[
        [
            "_time",
            "uid",
            "sleep_duration",
            "sleep_efficiency",
            "sleep_latency",
            "sleep_timing",
            "sleep_alertness",
            "sleep_breathing",
            "nwaso",
            "sleep_score",
        ] ]

    data_dicts = df_results.to_dict(orient="records")

    return list(df_results["sleep_score"]), data_dicts

def compute_weighted_score(df_day: pd.DataFrame) -> float:
    '''
    Weighs the sleep score for the current day.
    
    Arguments:
        df_day (pd.DataFrame): The df_results for the current day.
        
    Returns:
        avg (float): Weighted mean of the row for the current day.
    '''
    
    if df_day['sleep_duration'] is None or pd.isna(df_day['sleep_duration']):
        return None
    
    score_columns = ['sleep_duration','sleep_efficiency',
                     'sleep_latency', 'sleep_timing',
                     'sleep_alertness', 'sleep_breathing',
                     'nwaso']
    
    weight_duration = 0.6
    weight_others = (1.0 - weight_duration)/(len(score_columns)-1)
    avg = weight_duration * df_day['sleep_duration']
    for col in score_columns:
        if col == 'sleep_duration' or pd.isna(df_day[col]):
            continue
        avg += weight_others*df_day[col]
        
    return avg


if __name__ == "__main__":
    
    uid = 'iBohuTXBunTvDDElUyYnaQriiWD2'
    path_data = r'Sleep Score\Dr Narui'
    file_name_dp = "dp_iBohuTXBunTvDDElUyYnaQriiWD2.csv"
    file_name_dd = "dd_iBohuTXBunTvDDElUyYnaQriiWD2.csv"
    file_name_raw = "raw_iBohuTXBunTvDDElUyYnaQriiWD2.csv"
    file_name_ss = "sleep_score.csv"
    current_age = 68
    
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
    
    # Previous sleep_score (for comparisons)
    df_sleep_score = pd.read_csv(os.path.join(path_data, file_name_ss))
    df_sleep_score['_time'] = pd.to_datetime(df_sleep_score['_time'])
    
    # Daily prod (df) for many days
    folder = os.path.join(path_data, file_name_dp)
    df_days = pd.read_csv(folder, header = 1)
    days_list = list(df_days['_time'])
    df_days['_time'] = pd.to_datetime(df_days['_time'])
    
    # Daily detail (df_dd) for many days
    folder_dd = os.path.join(path_data, file_name_dd)
    df_dd_days = pd.read_csv(folder_dd, header=0)
    df_dd_days['_time'] = pd.to_datetime(df_dd_days['_time'])
    
    # Raw data (df_raw) for many days
    folder_raw = os.path.join(path_data, file_name_raw)
    df_raw_days = pd.read_csv(folder_raw, header=1, low_memory=False)
    df_raw_days['_time'] = pd.to_datetime(df_raw_days['_time'])
    
    # Fix timestamps to simulate InfluxDB query
    df_dd_query = df_dd_days.copy()
    df_raw_query = df_raw_days.copy()
    merged = pd.merge_asof(df_raw_query, df_dd_query[['_time', 'utc_offset_mins']], on='_time', direction='nearest')
    offsets = merged['utc_offset_mins']
    df_dd_query['_time'] = pd.to_datetime(df_dd_query['_time']) + pd.to_timedelta(df_dd_query['utc_offset_mins'],'min')
    df_raw_query['_time'] = df_raw_query['_time'] + pd.to_timedelta(offsets,'min')
    
    # Iterate over each day individually (same as firebase_conn_influx)
    all_results = []
    for idx in range(0, len(days_list)) :
        
        query_day = days_list[idx]
        query_day = query_day[:10]
        query_day = datetime.strptime(query_day, "%Y-%m-%d")
        query_dt = query_day.replace(hour=0, minute=0, second=0)

        start_time = query_dt.strftime( "%Y-%m-%dT%H:%M:%S.%fZ")
        yesterday_start_time = (query_dt - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        stop_time = (query_dt + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # (A) Daily Prod (df)
        df = df_days[(df_days['_time'] >= pd.to_datetime(start_time)) & (df_days['_time'] < pd.to_datetime(stop_time))]

        # (B) Raw data      
        df_raw = df_raw_query[(df_raw_query['_time'] >= pd.to_datetime(yesterday_start_time)) & (df_raw_days['_time'] < pd.to_datetime(stop_time))]

        # (C) Daily detail
        df_dd = df_dd_query[(df_dd_query['_time'] >= pd.to_datetime(yesterday_start_time)) & (df_dd_query['_time'] < pd.to_datetime(stop_time))]
        
        # (D) alt_df, Daily Prod of last two days
        alt_df = df_days[(df_days['_time'] >= pd.to_datetime(yesterday_start_time)) & (df_days['_time'] < pd.to_datetime(stop_time))]
        
        # (E) Previous sleep score (for comparisons)
        ss_df = df_sleep_score[ (df_sleep_score['_time'] >= pd.to_datetime(start_time)) &(df_sleep_score['_time'] < pd.to_datetime(stop_time))]
        if len(ss_df) != 0 :
            previous_ss = ss_df['sleep_score'].iloc[0]
        else:
            previous_ss = None
            
        # (F) firebase_conn_influx
        if df is None or df.empty:
            print("error: daily data is not available.")
            
        if df_raw is None or df_raw.empty:
            print("error: raw data is not available.")
            df_raw = None

        if df_dd is None or df_dd.empty:
            print("error: raw data is not available.")
            df_dd = None
        
        if "sleep_debt" not in df.columns or df["sleep_debt"].isna().all():
            query_day_str = query_day.strftime("%Y-%m-%d")
            sleep_debt = 0
            # sleep_debt = SleepDebt.calc_sleep_debt_sync(
            #     sync_client=db, uid=query_uid, date=query_day_str)
            
            if isinstance(sleep_debt, (int, float)):
                df["sleep_debt"] = sleep_debt
            else:
                print(f"Invalid sleep_debt value: {sleep_debt}")
        
        df["_time"] = pd.to_datetime(df["_time"])
        if "sleep_end_time_offset_mins" not in df.columns:
            df["sleep_end_time_offset_mins"] = 0  # Create the column with default value
        else:
            df["sleep_end_time_offset_mins"] = df["sleep_end_time_offset_mins"].fillna(0)

        if "sleep_start_time_include_latency_offset_mins" not in df.columns:
            df["sleep_start_time_include_latency_offset_mins"] = 0  # Create the column with default value
        else:
            df["sleep_start_time_include_latency_offset_mins"] = df["sleep_start_time_include_latency_offset_mins"].fillna(0)

        old_sleep_score = None
        # try:
        #     doc_ref = db.collection(query_uid).document(query_day.strftime("%Y-%m-%d"))
        #     doc = doc_ref.get()
        #     if doc.exists:
        #         daily_info = doc.to_dict().get("daily_info", {})
        #         sleep_score_info = daily_info.get("sleep_score", None)
        #         if sleep_score_info:
        #             old_sleep_score = sleep_score_info.get("0", None)

        # except Exception as e:
        #     print(f"Error fetching old sleep score from Firestore: {e}")
        
        empty_list = [None] * len(df)
        
        # (1) Sleep duration
        try:
            # user_profile_ref = db.collection(query_uid).document("user_profile")
            # current_user_info = user_profile_ref.get().to_dict()
            # current_age = 30  # Start with default

            # if current_user_info and "date_of_birth" in current_user_info:
            #     date_of_birth_str = current_user_info.get("date_of_birth")
            #     try:
            #         date_of_birth = datetime.datetime.strptime(
            #             date_of_birth_str, "%Y-%m-%d"
            #         )
            #         today = datetime.date.today()
            #         current_age = (
            #             today.year
            #             - date_of_birth.year
            #             - (
            #                 (today.month, today.day)
            #                 < (date_of_birth.month, date_of_birth.day)
            #             )
            #         )
            #     except (ValueError, TypeError):
            #         print(
            #             f"Warning: Invalid date_of_birth format: {date_of_birth_str}. Using default age of {current_age}."
            #         )
            # else:
            #     print(
            #         f"Warning: date_of_birth not found. Using default age of {current_age}."
            #     )

            duration_scores = sleep_duration_score(df, age=current_age)
        except Exception as e:
            print(f"Error calculating duration scores: {e}")
            duration_scores = empty_list
        
        # (2) Sleep efficiency
        try:
            efficiency_scores = sleep_efficiency_score(df)
        except Exception as e:
            print(f"Error calculating efficiency scores: {e}")
            efficiency_scores = empty_list

        # (3) Sleep latency
        try:
            latency_scores = sleep_latency_score(df)
        except Exception as e:
            print(f"Error calculating latency scores: {e}")
            latency_scores = empty_list

        # (4) Sleep timing
        try:
            timing_scores = sleep_timing_score(df, north_latitude, east_longitude)
        except Exception as e:
            print(f"Error calculating timing scores: {e}")
            timing_scores = empty_list
        
        # (5) Alertness
        try:
            if df_raw is not None and df_dd is not None:
                #df_dd['_time'] = pd.to_datetime(df_dd['_time']) 

                # Valid timestamps
                # df_dd['health_hr_mean'] = df_dd['health_hr_mean'].fillna(0)
                # df_dd = df_dd [df_dd['health_hr_mean'] != 0]

                #df_dd['_time'] = df_dd['_time'] + pd.to_timedelta(df_dd['utc_offset_mins'],'min')

                #df_raw['_time'] = pd.to_datetime(df_raw['_time']) 

                # # Fix offset
                # merged = pd.merge_asof(df_raw, df_dd[['_time', 'utc_offset_mins']], on='_time', direction='nearest')
                # offsets = merged['utc_offset_mins']

                # df_raw['_time'] = df_raw['_time'] + pd.to_timedelta(offsets,'min')
                # df_dd['_time'] = pd.to_datetime(df_dd['_time']) + pd.to_timedelta(df_dd['utc_offset_mins'],'min')

                # alt_df = daily_influx_conn.query_daily_data(query_uid, yesterday_start_time, stop_time)
                
                if alt_df is not None and not alt_df.empty:
                    alt_df["_time"] = pd.to_datetime(alt_df["_time"])
                    alertness_scores = alert_score(df_dd, df_raw, alt_df)
                else:
                    print("Alertness Error: daily data is not available.")
                    alertness_scores = empty_list
            else:
                alertness_scores = empty_list
        except Exception as e:
            print(f"Error calculating alertness scores: {e}")
            alertness_scores = empty_list
        
        # (6) Breathing score
        try:
            breathing_scores = breathing_score(df)
        except Exception as e:
            print(f"Error calculating breathing scores: {e}")
            breathing_scores = empty_list
        
        # (7) Number of awakeness score (N-WASO)
        try:
            no_sleep_data = (df["sleep_end_time_offset_mins"] == 0).all() and (df["sleep_start_time_include_latency_offset_mins"] == 0).all()
            if df_raw is not None and not no_sleep_data:
                nwaso_scores = nwaso_fn(df, df_raw)
            else:
                nwaso_scores = empty_list
        except Exception as e:
            print(f"Error calculating N-WASO scores: {e}")
            nwaso_scores = empty_list
            
        # (8) Sleep score
        sleep_score, df_results = sleep_score_fn(
            df,
            uid,
            duration_scores,
            efficiency_scores,
            latency_scores,
            timing_scores,
            alertness_scores,
            breathing_scores,
            nwaso_scores,
        )
        
        # Format
        df_results_df = {}
        for key in df_results[0].keys():
            df_results_df[key] = [df_results[0][key]]
        df_results_df = pd.DataFrame(df_results_df)
        df_results_df['previous_sleep_score'] = previous_ss
        all_results.append(pd.DataFrame(df_results_df))
        
    all_results = pd.concat(all_results, axis = 0).reset_index(drop = True)
    sleep_data = df_days[['_time', 'sleep_total_time_true', 'sleep_awake_time_include_latency']]
    sleep_data['sleep_hours'] = (sleep_data['sleep_total_time_true'] - sleep_data['sleep_awake_time_include_latency'])/60
    sleep_data['sleep_duration_score'] = all_results['sleep_duration']
    sleep_data['sleep_score'] = all_results['sleep_score']
    sleep_data['previous_sleep_score'] = all_results['previous_sleep_score']
    sleep_data['uid'] = 'dr_narui'
    sleep_data = sleep_data.dropna(subset=['previous_sleep_score'])