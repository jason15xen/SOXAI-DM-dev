import numpy as np
from scipy import interpolate
from .base_model import BaseModel


class ActivityModel(BaseModel):
    def __init__(self, csv_file_name, day_list, day, local_time_zone_minus):
        super().__init__(csv_file_name, day_list, day, local_time_zone_minus, 'activity')

    def activity_calculation(features, user_info: dict):
        from .common import filter_valid
        target_step = 10000
        user_weight = 70
        if user_info is not None:
            if 'step_goal' in user_info.keys() and user_info['step_goal'] is not None:
                target_step = int(user_info['step_goal'])
            if 'weight' in user_info.keys() and user_info['weight'] is not None:
                user_weight = int(user_info['weight'])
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
        return filter_valid(features), daily_info
    
    @BaseModel.common_process
    def activity_calculation_from_csv(features, user_info: dict = None):
        return ActivityModel.activity_calculation(features, user_info)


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
