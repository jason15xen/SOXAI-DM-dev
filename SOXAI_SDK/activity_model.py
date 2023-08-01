import numpy as np
from scipy import interpolate
from sklearn.base import BaseEstimator, RegressorMixin
from .util.filter import filter_valid


class ActivityModel(BaseEstimator, RegressorMixin):
    def __init__(self, user_info=None):
        self.user_info = user_info
        self.features = None
        self.daily_info = None
        self.categories = None
    
    def fit(self, features, y=None):
        target_step = 10000
        user_weight = 70
        if self.user_info is not None:
            if 'step_goal' in self.user_info.keys() and self.user_info['step_goal'] is not None:
                target_step = int(self.user_info['step_goal'])
            if 'weight' in self.user_info.keys() and self.user_info['weight'] is not None:
                user_weight = int(self.user_info['weight'])
        target_step = 10000  # fix target step doesn't change with user's setting

        filt_step_by_amount = lambda x: 0 if x < 80 else x
        features['steps'] = list(map(filt_step_by_amount, features['steps']))
        total_steps = np.sum(features['steps'])
        calorie_conv = lambda x: int(steps_to_kcal(x, user_weight) if x > 5 else 0)
        features['calorie'] = list(map(calorie_conv, np.array(features['steps'])))
        total_calories = np.sum(features['calorie'])
        daily_info = {}
        actvity_socore = cal_activity_score_by_step(total_steps, target_step)
        daily_info['activity_score'] = actvity_socore
        daily_info['activity_steps'] = total_steps
        daily_info['activity_calories'] = total_calories
        activity_categories = convert_flg_to_activity_category(features['act_mlc'])
        self.features = filter_valid(features)
        self.categories = create_activity_cluster(activity_categories, features['time'], features['steps'])
        self.daily_info = daily_info
        return self
    
    def transform(self, features, y=None):
        return self.features, self.daily_info, self.categories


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


def steps_to_kcal(total_steps, weight=70):
    if total_steps < 0:
        return 0
    weight_x = [45, 55, 64, 73, 82, 91, 100, 114, 125, 136]
    kcal_y =   [0.028, 0.032, 0.038, 0.045, 0.049, 0.055, 0.060, 0.068, 0.075, 0.082]
    interpolate_func = interpolate.interp1d(weight_x, kcal_y, kind='linear', fill_value='extrapolate')
    return round(total_steps * interpolate_func(weight), 1)


def convert_flg_to_activity_category(act_mlc_list):
    new_act_mlc = []
    for act_mlc in act_mlc_list:
        if act_mlc == 0:
            new_act_mlc.append("error")
        elif act_mlc >= 1 and act_mlc <= 8:
            new_act_mlc.append("no_output")
        elif act_mlc >= 9 and act_mlc <= 12:
            new_act_mlc.append("walk")
        else:
            new_act_mlc.append("run")
    return new_act_mlc


def create_activity_cluster(act_mlc_list: list, time_list: list, steps_list: list):
    if len(act_mlc_list) <= 2:
        return []
    count = 0
    act_mlc_store = None
    activity_cluster = []
    steps_store = []
    activity_start = False
    for i in range(len(act_mlc_list)):
        if act_mlc_list[i] in ['walk', 'run']:
            steps_store.append(steps_list[i])
        if act_mlc_list[i] == act_mlc_store:
            count += 1
        else:
            # when activity_type change, if activity_start register activity cluster
            if activity_start:
                calories = steps_to_kcal(steps_to_kcal(np.sum(steps_store)))
                end_time = time_list[i]
                duration = (end_time - start_time).total_seconds() / 60
                activity_cluster.append({
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": duration,
                    "type": act_mlc_store,
                    "calories": calories,
                    "calories_per_minute": calories / duration,
                    "distance": 0
                })
                activity_start = False
            # when activity_type change, reset count and steps_store and replace act_mlc_store
            # when steps_store start charge, not reset steps_store
            count = 0
            if len(steps_store) >= 2:
                steps_store = []
            if act_mlc_list[i] in ['walk', 'run']:
                act_mlc_store = act_mlc_list[i]
        # when same activity_type continue more than 15 minutes, new activity start
        if count == 2:
            activity_start = True
            start_time = time_list[i-2]
    return activity_cluster
