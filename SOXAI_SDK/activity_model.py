# -*- coding: utf-8 -*-
import numpy as np
from scipy import interpolate
from sklearn.base import BaseEstimator, RegressorMixin
from .util.filter import filter_valid, filter_to_5_10_15min
import pandas as pd
import datetime


class ActivityModel(BaseEstimator, RegressorMixin):
    def __init__(self, user_info=None, interval_time=5):
        self.user_info = user_info
        self.features = None
        self.daily_info = None
        self.categories = None
        self.interval_time = interval_time

    def fit(self, features, y=None):
        target_step = 10000
        user_weight = 60
        user_height = 165
        age = 30
        gender = 0.5 # 1 for male, 0 for female


        def get_user_info(key, convert_func, default_value):
            try:
                return convert_func(self.user_info[key])
            except:
                return default_value
           

        if self.user_info is not None:
            target_step = get_user_info('step_goal', int, target_step)
            user_weight = get_user_info('weight', float, user_weight)
            user_height = get_user_info('height', float, user_height)

            # Get gender
            gender_converter = lambda x: 1 if x == 'male' or str(x).isdigit() and int(x) == 1 else 0
            gender = get_user_info('gender', gender_converter, gender)

            # Filter age
            birth_year = get_user_info('date_of_birth', lambda x: int(x.split('-')[0]), 1990)
            age = datetime.datetime.now().year - birth_year
            age = 30 if age < 0 or age > 120 else age
           
            
        target_step = 10000  # fix target step doesn't change with user's setting

    def get_user_info(self, key, convert_func, default_value):
        try:
            return convert_func(self.user_info[key])
        except:
            return default_value

    def calc_daily_detail(self, features):
        """
        Calculate the daily detail information from the input features.
        Args:
            features: dict, the input features dict
        Returns:
            result_dict: dict, the output daily detail information including filtered features and features with invalid data
        """
        result_dict = {}
        # obtain user info
        user_weight = self.get_user_info("weight", float, 60.0)
        target_step = self.get_user_info('step_goal', int, 10000)
        # TODO : fixed value?
        target_step = 10000
        # calculate calories and steps
        filt_step_by_amount = lambda x: 0 if x < 20 else x
        features['steps'] = list(map(filt_step_by_amount, features['steps']))
        calorie_conv = lambda x: int(steps_to_kcal(x, user_weight) if x > 5 else 0)
        features['calorie'] = list(map(calorie_conv, np.array(features['steps'])))
        result_dict["daily_detail_with_invalid"] = features
        # extract valid data
        features = filter_valid(features)
        result_dict["daily_detail"] = features
        return result_dict

    def calc_daily(self, features):
        """
        Calculate the daily summary information from the input features.
        Args:
            features: dict, the calculated daily detail features dict with invalid data
        Returns:
            daily_info: dict, the output daily summary information
        """
        # obtain user info
        target_step = self.get_user_info('step_goal', int, 10000)
        # TODO : fixed value?
        target_step = 10000
        user_weight = self.get_user_info("weight", float, 60.0)
        user_height = self.get_user_info("height", float, 165.0)
        gender_converter = lambda x: 1 if x == 'male' or str(x).isdigit() and int(x) == 1 else 0
        gender = self.get_user_info('gender', gender_converter, 0)
        birth_year = self.get_user_info('date_of_birth', lambda x: int(x.split('-')[0]), 1990)
        age = datetime.datetime.now().year - birth_year
        age = 30 if age < 0 or age > 120 else age
        # calculate total steps and calories
        total_steps = int(np.sum(features['steps']))
        total_calories = int(np.sum(features['calorie']))
        # calculate activity score
        daily_info = {}
        activity_score = cal_activity_score_by_step(total_steps, target_step)
        # calculate each data of DailyData
        daily_info['activity_score'] = int(activity_score)
        daily_info['activity_steps'] = total_steps
        daily_info['activity_calories'] = total_calories
        daily_info['activity_ree_calories'] = float(cal_ree_calorie(gender, user_weight, user_height, age))
        return daily_info
    
    def create_categories(self, filterd_features):
        """
        Create activity categories from the input features.
        Args:
            features: dict, the calculated daily detail features dict with invalid data
        Returns:
            categories: list, the output activity categories list
        """
        # obtain user info
        # For 5min interval data, features['act_mlc'] is :  [['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00'], ['00', '00', '00', '00', '00']]
        # For 1min interval data, features['act_mlc'] is :  [['01'], ['01'], ['01'], ['01'], ['01'], ['01'], ['01'], ['01'], ['01'], ['01']]

        # Need to convert different interval data to same 5min interval data.
        # save features to json

        # For debug:
        # import json
        # # Convert Timestamp objects to strings for JSON serialization
        # features_for_json = features.copy()
        # if 'time' in features_for_json:
        #     features_for_json['time'] = [t.isoformat() if hasattr(t, 'isoformat') else str(t) for t in features_for_json['time']]
        
        # with open('workout_features.json', 'w') as f:
        #     json.dump(features_for_json, f, indent=2)
        features = aggregate_to_5min_interval(filterd_features)

        user_weight = self.get_user_info("weight", float, 60.0)
        activity_time_window = filter_to_5_10_15min(self.get_user_info("activity_time_window", int, 15))
       
        # Get the most frequent activity and the second frequent activity from “act_mlc” list each specific mins
        act_mlc = create_by_5min_activity_type_list(features['act_mlc'], activity_time_window)
        # Get swimming activity from “act_mlc” list which exclude noise.
        act_mlc_swimming = correct_swimming_noise(features['act_mlc'])
        # Get the most frequent activity and the second frequent activity from “act_mlc” list each specific mins
        act_mlc_swimming = create_by_5min_activity_type_list(act_mlc_swimming, activity_time_window)
        # Create activity cluster which is related to “walk”, “run”, “bicycle” using the data list from “act_mlc”
        categories_except_swimming = create_activity_cluster(act_mlc, features['time'], features['steps'], activity_time_window, ['walk', 'run', 'bicycle'], user_weight, features['act_mlc'])
        # Create activity cluster which is related to “swimming” using the data list from “act_mlc”
        categories_swimming = create_activity_cluster(act_mlc_swimming, features['time'], features['steps'], activity_time_window, ['swimming'], user_weight, features['act_mlc'])
        # Combine above data list. (Prioritize swimming data)
        categories = remove_time_duplicate_categories(categories_except_swimming, categories_swimming)
        return categories

def cal_ree_calorie(sex, weight, height, age):
    # refer https://www.sciencedirect.com/science/article/abs/pii/S0002916523166986
    return 9.99 * weight + 6.25 * height - 4.92 * age + 166 * sex - 161

def cal_activity_score_by_step(steps, target_value=10000):
    from .common import linear_score_model
    lower_threshold = target_value * 0.2
    upper_threshold = target_value * 2
    if steps is None:
        return 0
    if steps < lower_threshold:
        return linear_score_model(steps, (0, 0), (lower_threshold, 10))
    elif steps >= lower_threshold and steps < target_value:
        return linear_score_model(steps, (lower_threshold, 10), (target_value, 80))
    elif steps >= target_value and steps < upper_threshold:
        return linear_score_model(steps, (target_value, 80), (upper_threshold, 99))
    else:
        return 100
    # return linear_score_model(steps, (2000, 10), (target_value, max_score))


def steps_to_kcal(total_steps, weight=70.4):
    if total_steps < 0:
        return 0
    weight_x = [45, 55, 64, 73, 82, 91, 100, 114, 125, 136]
    kcal_y =   [0.028, 0.032, 0.038, 0.045, 0.049, 0.055, 0.060, 0.068, 0.075, 0.082]
    interpolate_func = interpolate.interp1d(weight_x, kcal_y, kind='linear', fill_value='extrapolate')
    return round(total_steps * interpolate_func(weight), 1)


def create_by_5min_activity_type_dict(act_mic: float, activity_time_window):
    from collections import Counter
    act_mic_dict = {}
    counter = Counter(act_mic)
    # extract most frequent value in 5 min
    act_mic_dict["value"] = int(counter.most_common()[0][0])
    # if activity_time_window = 5min, set 3 times threshold.
    if activity_time_window == 5:
        if counter.most_common()[0][1] <= 2:
            act_mic_dict["value"] = 0
        return act_mic_dict
    # if 2 kinds of most frequent value, impute by checking before/after value
    if len(counter.most_common()) >= 2 and counter.most_common()[0][1] == counter.most_common()[1][1]:
        act_mic_dict["second_value"] = int(counter.most_common()[1][0])
    # if more than 3 kinds of most frequent value, set act_mlc 0
    if len(counter.most_common()) >= 3 and counter.most_common()[0][1] == counter.most_common()[1][1] == counter.most_common()[2][1]:
        act_mic_dict["value"] = 0
    return act_mic_dict


# from act_mlc rawdata (5 series number), extract most frequent number.
def create_by_5min_activity_type_list(act_mic_list, activity_time_window):
    act_mic_list_new = act_mic_list.copy()
    for i in range(len(act_mic_list_new)):
        act_mic_list_new[i] = create_by_5min_activity_type_dict(act_mic_list_new[i], activity_time_window)
    for i in range(len(act_mic_list_new)):
        # if 2 kinds of most frequent value, impute by comparing before/after value. 
        if "second_value" in act_mic_list_new[i] and i > 0 and i < len(act_mic_list_new) - 1:
            if act_mic_list_new[i-1] == act_mic_list_new[i]["value"] == act_mic_list_new[i+1]["value"] or \
                act_mic_list_new[i-1] == act_mic_list_new[i]["value"] == act_mic_list_new[i+1].get("second_value") or \
                act_mic_list_new[i-1] == act_mic_list_new[i].get("second_value") == act_mic_list_new[i+1]["value"] or \
                act_mic_list_new[i-1] == act_mic_list_new[i].get("second_value") == act_mic_list_new[i+1].get("second_value"):
                act_mic_list_new[i] = act_mic_list_new[i-1]
            else:
                act_mic_list_new[i] = act_mic_list_new[i]["value"]
        else:
            act_mic_list_new[i] = act_mic_list_new[i]["value"]
    return act_mic_list_new


def correct_swimming_noise(act_mlc_list):
    act_mlc_list_swimming = act_mlc_list.copy()
    for i in range(len(act_mlc_list_swimming)):
        temp_list = []
        for act_mlc in act_mlc_list_swimming[i]:
            temp_list.append(int(act_mlc))
        if "05" in act_mlc_list_swimming[i] and np.mean(temp_list) >= 5:
            act_mlc_list_swimming[i] = ["05", "05", "05", "05", "05"]
    return act_mlc_list_swimming


def convert_act_mlc_to_activity_category(act_mlc_list):
    act_category_list = []
    for act_mlc in act_mlc_list:
        if act_mlc == 0:
            act_category_list.append("error")
        elif int(act_mlc) == 5:
            act_category_list.append("swimming")
        elif int(act_mlc) == 6:
            act_category_list.append("bicycle")
        elif act_mlc >= 1 and act_mlc <= 4:
            act_category_list.append("no_output")
        elif act_mlc >= 7 and act_mlc <= 12:
            act_category_list.append("walk")
        else:
            act_category_list.append("run")
    return act_category_list



def aggregate_to_5min_interval(data, target_length=5):
    # Support feature input like: {
    # 'time': ['2024-09-19T03:03:00+09:00', '2024-09-19T03:04:00+09:00', '2024-09-19T03:05:00+09:00', ...],
    #  'act_mlc':  [['01'], ['09'], ['01'], ['01'], ['01'], ['01'], ['01'], ['06'], ['01'], ['01']...], 
    #  'steps': [11,22,33,...]}

    # Output feature format like: {
    # 'time': ['2024-09-19T03:00:00+09:00', '2024-09-19T03:05:00+09:00', ...],
    #  'act_mlc':  [['01', '09', '01', '01', '01'], ['01', '06', '01', '01', '01'], ...], 
    #  'steps': [11+22+33+44+55,...]}

    # We want to convert data to the format based on 5-min interval, so we need to aggregate the data based on 5-min interval

    df = pd.DataFrame(data)
    df['time'] = pd.to_datetime(df['time'])
    df.set_index('time', inplace=True)
    # Custom aggregation function for act_mlc
    def aggregate_act_mlc(x):
        # Check if the group is empty
        if len(x) == 0 or len(x.index) == 0:
            return ['00'] * target_length
            
        # Get the time window information
        group_start_time = x.index[0]
        group_end_time = x.index[-1]
        interval_start = group_start_time.floor('5T')  # 5-minute interval start
        interval_end = interval_start + pd.Timedelta(minutes=5)  # 5-minute interval end
        
        # Collect all act_mlc values in this 5-minute window
        combined_act_mlc = []
        for item in x:
            if item and len(item) > 0:  # Check if item is not empty
                combined_act_mlc.extend(item)  # Add all elements from the list
        
        # If we have collected values, pad with "00" to reach target_length
        if combined_act_mlc:
            # If we have more than target_length elements, keep the first target_length
            if len(combined_act_mlc) > target_length:
                combined_act_mlc = combined_act_mlc[:target_length]
            # If we have fewer than target_length elements, pad based on time position
            elif len(combined_act_mlc) < target_length:
                missing_count = target_length - len(combined_act_mlc)
                
                # Calculate where the data is positioned within the 5-minute interval
                data_center_time = group_start_time + (group_end_time - group_start_time) / 2
                interval_center_time = interval_start + pd.Timedelta(minutes=2.5)
                
                # If data is closer to the start of interval, pad right (append "00")
                # If data is closer to the end of interval, pad left (prepend "00")
                if data_center_time <= interval_center_time:
                    # Data is in first half, pad right
                    combined_act_mlc.extend(['00'] * missing_count)
                else:
                    # Data is in second half, pad left
                    combined_act_mlc = ['00'] * missing_count + combined_act_mlc
                    
            return combined_act_mlc
        else:
            # If no valid act_mlc found, return array filled with "00"
            return ['00'] * target_length
    
    # Resample to 5-minute intervals, aggregating steps by sum and act_mlc by combining
    df_5min = df.resample('5T').agg({
        'steps': 'sum',
        'act_mlc': aggregate_act_mlc
    }).reset_index()
    
    return df_5min.to_dict(orient='list')

def create_activity_cluster(act_mlc_list: list, time_list: list, steps_list: list, activity_time_window, detect_activity_list, weight, act_list):
    act_category_list = convert_act_mlc_to_activity_category(act_mlc_list)
    activity_min_length = int(activity_time_window / 5)
    if len(act_category_list) <= activity_min_length - 1:
        return []
    count = 0
    act_category_store = None
    activity_cluster = []
    steps_store = []
    activity_start = False
    walk_count = 0
    run_count = 0
    td_time_window = datetime.timedelta(minutes=activity_time_window)
    for i in range(len(act_category_list)):
        if i >= 1 and (time_list[i] - time_list[i-1]).seconds > 300:
            if activity_start:
                end_index = i-1
                add_activity_cluster(start_time, time_list[i-1], activity_cluster, steps_store, act_category_store, walk_count, run_count, weight, start_index, end_index, act_list)
                activity_start = False
            act_category_store = None
        if act_category_list[i] == act_category_store or (act_category_list[i] in ["walk", "run"] and act_category_store in ["walk", "run"]):
            count += 1
        else:
            # when act_category change, if activity_start, register activity cluster
            if activity_start:
                end_index = i-1
                add_activity_cluster(start_time, time_list[i-1], activity_cluster, steps_store, act_category_store, walk_count, run_count, weight, start_index, end_index, act_list)
                activity_start = False
            # when act_category change, reset count, steps_store and replace act_category_store
            count = 0
            steps_store = []
            walk_count = 0
            run_count = 0
            if act_category_list[i] in detect_activity_list:
                act_category_store = act_category_list[i]
            else:
                act_category_store = None
        if act_category_list[i] in detect_activity_list:
            steps_store.append(steps_list[i])
            walk_count, run_count = add_walk_run_count(act_category_list[i], walk_count, run_count)
        # when same act_category continue more than 15 minutes, new activity_cluster start
        if count == activity_min_length - 1 and act_category_store is not None:
            activity_start = True
            start_index = i - activity_min_length + 1
            start_time = time_list[i] - td_time_window
            start_time = start_time +  datetime.timedelta(minutes=5)
        # for case activity_cluster continue until last index
        if i == len(act_category_list) - 1 and activity_start:
            end_index = i
            add_activity_cluster(start_time, time_list[i], activity_cluster, steps_store, act_category_store, walk_count, run_count, weight, start_index, end_index, act_list)
    return activity_cluster

limit_2dig_float = lambda x: float(f'{x:.2f}')

def add_activity_cluster(start_time, end_time, activity_cluster, steps_store, act_category_store, walk_count, run_count, weight, start_index, end_index, act_mlc_list):
    calories = steps_to_kcal(np.sum(steps_store))
    duration = (end_time - start_time).total_seconds() / 60
    cluster_dict = {
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration": float(duration),
        "type": act_category_store,
        "calories": float(calories),
        "calories_per_minute": limit_2dig_float(calories / duration), 
        "distance": 0
    }
    # case walk run mix cluster
    if walk_count > 0 and run_count > 0:
        walk_ratio = walk_count / (walk_count + run_count)
        if walk_ratio >= 0.5:
            cluster_dict["type"] = "walk"
        else:
            cluster_dict["type"] = "run"
        cluster_dict["walk_count"] = int(walk_count)
        cluster_dict["run_count"] = int(run_count)
    act_mlc_cluster_mean = calculate_cluster_mean(act_mlc_list, start_index, end_index)
    cluster_dict["mean"] = act_mlc_cluster_mean
    if cluster_dict["type"] == "walk" and act_mlc_cluster_mean <= 7:
        return
    if cluster_dict["type"] == "bicycle" and act_mlc_cluster_mean <= 6.4:
        return
    activity_cluster.append(cluster_dict)


def calculate_cluster_mean(act_mlc_list, start_index, end_index):
    cluster_list = []
    for i in range(start_index, end_index):
        cluster_list.extend(map(int, act_mlc_list[i]))
    return np.mean(cluster_list)


def add_walk_run_count(type, walk_count, run_count):
    if type == "walk":
        walk_count += 1
    elif type == "run":
        run_count += 1
    return walk_count, run_count

# if time duplicate, swimming prior
def remove_time_duplicate_categories(categories_except_swimming, categories_swimming):
    categories_except_swimming_new = []
    for i in range(len(categories_except_swimming)):
        for category_swimming in categories_swimming:
            if pd.Timestamp(categories_except_swimming[i]['start_time']) < pd.Timestamp(category_swimming['end_time']) and \
               pd.Timestamp(categories_except_swimming[i]['end_time']) > pd.Timestamp(category_swimming['start_time']):
                break
        else:
            categories_except_swimming_new.append(categories_except_swimming[i])
    categories = categories_except_swimming_new + categories_swimming
    categories = sorted(categories, key=lambda x: x['start_time'])
    return categories
