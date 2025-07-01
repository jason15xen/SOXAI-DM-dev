import pandas as pd
import os
from scipy.stats import norm
from scipy.interpolate import interp1d
import numpy as np
from datetime import timedelta, datetime
from astral import Astral  # astral==1.10.1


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
        return np.nan

    elif sleep_recommendation[0] <= last_sleep <= sleep_recommendation[1]:
        return 100
    elif sleep_recommendation[0] <= last_sleep - recent_debt <= sleep_recommendation[1]:
        return 100

    std = sleep_recommendation[1] - np.mean(sleep_recommendation)
    avg = np.mean(sleep_recommendation)
    if last_sleep < sleep_recommendation[0]:  # less tolerance
        if age < 65:
            return get_score(last_sleep, avg, 4 * std)  # less tolerance
        else:
            return get_score(last_sleep, avg, 6 * std)  # more tolerance

    else:
        if age >= 65:
            return get_score(last_sleep, avg, 5 * std)  # less tolerance
        else:
            return get_score(last_sleep, avg, 6 * std)  # more tolerance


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
        last_sleep_time = (df["sleep_total_time_true"] - df["sleep_awake_time"]) / 60
        if "sleep_debt" in df.columns:
            debt = df["sleep_debt"]
        else:
            debt = [0] * len(df)
        duration_contributor = []
        for day in range(len(df)):
            last_sleep = last_sleep_time[day]
            recent_debt = debt[day]
            duration_contributor.append(
                sleep_measure(last_sleep, recent_debt, sleep_recommendation, age)
            )
        return duration_contributor
    except Exception as e:
        print(f"Error in sleep_duration_score: {e}")
        return []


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
        nightly_wakeups = df["sleep_awake_time"]
        sleep_time = df["sleep_total_time_true"]
        efficiency_contributor = []
        for i in range(len(df)):
            efficiency = (sleep_time[i] - nightly_wakeups[i]) / sleep_time[i] * 100
            efficiency_contributor.append(efficiency)
        return efficiency_contributor
    except Exception as e:
        print(f"Error in sleep_efficiency_score: {e}")
        return []


def sleep_latency_score(df: pd.DataFrame):
    """Calculates the sleep latency score for the previous night.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.

    Returns: latency_contributor(float): the latency score from the previous night.
    """
    try:
        ideal_latency = (10, 20)
        sleep_latency = df["sleep_latency"]
        latency_contributor = []
        for latency in sleep_latency:
            if latency <= 0:
                score = np.nan
            elif ideal_latency[0] <= latency <= ideal_latency[1]:
                score = 100
            else:
                avg = np.mean(ideal_latency)
                if latency <= ideal_latency[0]:
                    score = get_score(latency, avg, 12)
                else:
                    score = get_score(latency, avg, 30)
            latency_contributor.append(score)
        return latency_contributor
    except Exception as e:
        print(f"Error in sleep_latency_score: {e}")
        return []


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

    if df["sleep_total_time_true"] == 0:
        return np.nan
    else:
        sleep_start = today + timedelta(minutes=int(df["sleep_start_time_offset_mins"]))
        sleep_end = today + timedelta(minutes=int(df["sleep_end_time_offset_mins"]))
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


def sleep_timing_score(df: pd.DataFrame, location=None):
    """Calculates the sleep timing score for recent days.

    Arguments:
        df (pd.DataFrame): the daily prod dataframe of the user.
        location (str): the user's location (for the sunset and sunrise times)

    Returns:
        sleep_timings(list): a list of the sleep timing scores for recent days.
    """
    try:
        sleep_timings = []
        if location:
            for day in range(len(df)):
                a = Astral()
                a.solar_depression = "civil"
                city = a[location]
                today = pd.to_datetime(df["_time"].iloc[day]).replace(tzinfo=None)
                yesterday = (today - timedelta(days=1)).replace(tzinfo=None)
                sunrise = city.sun(date=today, local=True)["sunrise"].replace(
                    tzinfo=None
                )
                sunset = city.sun(date=yesterday, local=True)["sunset"].replace(
                    tzinfo=None
                )
                midpoint_start = sunset + timedelta(
                    seconds=(sunrise - sunset).total_seconds() / 2
                )
                midpoint_end = midpoint_start + timedelta(hours=3)
                df_sub = df.iloc[day, :]
                score = evaluate_timing(df_sub, today, midpoint_start, midpoint_end)
                sleep_timings.append(score)
        else:
            for day in range(len(df)):
                today = pd.to_datetime(df["_time"].iloc[day]).replace(tzinfo=None)
                midpoint_start = pd.to_datetime(df["_time"].iloc[day]).replace(
                    tzinfo=None
                )
                midpoint_end = midpoint_start + timedelta(hours=3)
                df_sub = df.iloc[day, :]
                score = evaluate_timing(df_sub, today, midpoint_start, midpoint_end)
                sleep_timings.append(score)
        return sleep_timings
    except Exception as e:
        print(f"Error in sleep_timing_score: {e}")
        return []


def alert_score(df_dd: pd.DataFrame, df_raw: pd.DataFrame, df: pd.DataFrame):
    """Calculates the user's alertness for recent days.
    Arguments:
        df_dd(pd.DataFrame): the daily detail dataframe of the user.
        df_raw (pd.DataFrame): the raw data dataframe of the user.
        df (pd.DataFrame): the daily prod dataframe of the user.
    Returns:
        alertness (list): the alertness contributors for recent days.
    """

    alertness_contributor = [np.nan]
    for day in range(1, len(df)):
        today = df["_time"].iloc[day]
        yesterday = today - timedelta(days=1)

        if yesterday == df["_time"].iloc[day - 1]:
            wakeup = yesterday + timedelta(
                minutes=int(df["sleep_end_time_offset_mins"].iloc[day - 1])
            )
        else:
            wakeup = yesterday

        bedtime = today + timedelta(
            minutes=int(df["sleep_start_time_offset_mins"].iloc[day])
        )

        # Valid measurements
        valid_dd = df_dd[df_dd["_time"] >= wakeup]
        valid_dd = valid_dd[valid_dd["_time"] <= bedtime]

        # Sleep_f measurements
        sub_df = df_raw[df_raw["_time"] >= wakeup]
        sub_df = sub_df[sub_df["_time"] <= bedtime]
        sub_df = sub_df[sub_df["_time"].isin(valid_dd["_time"])]

        alertness = max(0, (4 - np.nanmean(sub_df["sleep_f"])) / 4 * 100)
        alertness = min(100, alertness)
        alertness_contributor.append(alertness)

    return alertness_contributor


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
            minutes=int(df["sleep_start_time_offset_mins"].iloc[0]))
    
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
        ahi = df["sleep_ahi_max"]
        sleep_time = df["sleep_total_time_true"]
        sleep_time = sleep_time.fillna(0)

        ahi_scores = []
        ahi_limit = 20  # everything over will be 0
        for i in range(len(ahi)):
            value = ahi[i]
            if value == -1 or sleep_time[i] == 0:
                score = np.nan
            elif value == 0:
                score = 100
            else:
                score = max((ahi_limit - value) / ahi_limit * 100, 0)
            ahi_scores.append(score)

        return ahi_scores
    except Exception as e:
        print(f"Error in breathing_score: {e}")
        return []


def sleep_score_fn(
    df: pd.DataFrame,
    uid: str,
    duration_scores: list,
    efficiency_scores: list,
    latency_scores: list,
    timing_scores: list,
    alertness_scores: list,
    breathing_scores: list,
    nwaso_scores: list,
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

    # Step 1: Modify contributor values
    df_results.replace(0, 1, inplace=True)  # If value is 0, change to 1
    df_results.fillna(0, inplace=True)  # If Null/NaN, change to 0

    def calculate_sleep_score(row):
        if row["sleep_duration"] == 0:
            return 0  # If sleep_duration is 0, sleep_score must be 0
        non_zero_values = row[row != 0]
        return non_zero_values.mean()

    df_results["sleep_score"] = df_results.apply(calculate_sleep_score, axis=1)

    # Add the '_time' and 'uid' columns
    df_results["_time"] = df["_time"]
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
        ]
    ]

    data_dicts = df_results.to_dict(orient="records")

    return list(df_results["sleep_score"]), data_dicts


if __name__ == "__main__":

    uid = "0Lgy9WP2ZGaeyZgUAf2dG8ySQk13"
    path_dd = r"C:\Users\SabrinaCrepaldi\Desktop\Readiness Score\Machine Learning\Good datasets\Female"
    path_raw = r"C:\\Users\\SabrinaCrepaldi\\Desktop\\Sleep Score\\user_data"
    file_name_dp = "0Lgy9WP2ZGaeyZgUAf2dG8ySQk13_2.csv"
    file_name_dd = "0Lgy9WP2ZGaeyZgUAf2dG8ySQk13.csv"

    folder = os.path.join(path_dd, file_name_dp)
    df = pd.read_csv(folder)
    df["_time"] = pd.to_datetime(df["_time"])
    df["sleep_end_time_offset_mins"] = df["sleep_end_time_offset_mins"].fillna(0)
    df["sleep_start_time_offset_mins"] = df["sleep_start_time_offset_mins"].fillna(0)

    age = 40  # default for now

    # (1) Sleep duration
    duration_scores = sleep_duration_score(df, age)

    # (2) Sleep efficiency
    efficiency_scores = sleep_efficiency_score(df)

    # (3) Sleep latency
    latency_scores = sleep_latency_score(df)

    # (4) Sleep timing
    location = "Tokyo"
    timing_scores = sleep_timing_score(df, location)

    # (5) Alertness

    # (A) Daily detail data (get validity and offset minutes)
    folder_dd = os.path.join(path_dd, file_name_dd)
    df_dd = pd.read_csv(folder_dd, header=0)
    df_dd["_time"] = pd.to_datetime(df_dd["_time"])

    # Valid timestamps
    df_dd["health_hr_mean"] = df_dd["health_hr_mean"].fillna(0)
    df_dd = df_dd[df_dd["health_hr_mean"] != 0]

    df_dd["_time"] = df_dd["_time"] + pd.to_timedelta(df_dd["utc_offset_mins"], "min")

    # (B) Raw data
    folder_raw = os.path.join(path_raw, file_name_dd)
    df_raw = pd.read_csv(folder_raw, header=1, low_memory=False)
    df_raw["_time"] = pd.to_datetime(df_raw["_time"])

    # Fix offset
    merged = pd.merge_asof(
        df_raw, df_dd[["_time", "utc_offset_mins"]], on="_time", direction="nearest"
    )
    offsets = merged["utc_offset_mins"]

    df_raw["_time"] = df_raw["_time"] + pd.to_timedelta(offsets, "min")
    df_dd["_time"] = pd.to_datetime(df_dd["_time"]) + pd.to_timedelta(
        df_dd["utc_offset_mins"], "min"
    )

    # (C) Alertness score
    alertness_scores = alert_score(df_dd, df_raw, df)

    # (6) Breathing score
    breathing_scores = breathing_score(df)

    # (7) Number of awakeness score (N-WASO)
    nwaso_scores = nwaso_fn(df, df_raw)

    # (7) Sleep score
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
