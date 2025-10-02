import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class HealthModel(BaseEstimator, RegressorMixin):
    def __init__(self, interval_time=5, is_interpolate=True):
        self.features = None
        self.daily_info = None
        self.interval_time = interval_time
        self.is_interpolate = is_interpolate

    def fit(self, features, y=None):
        # calculate daily detail
        daily_detail_dict = self.calc_daily_detail(features)
        # calculate daily summary
        daily_info = self.calc_daily(daily_detail_dict['daily_detail_with_invalid'])
        # set the features and daily_info
        self.features = daily_detail_dict['daily_detail']
        self.daily_info = daily_info
        return self
    
    def transform(self, features):
        return self.features, self.daily_info
    
    def calc_daily_detail(self, features):
        from .common import apply_func_on
        from .util.filter import filter_valid
        # define the scoring functions and filters
        # spo2 score, when spo2 is lower than 85, spo2_score is 100
        spo2_cal = lambda x: int(100 - (x - 0.7) / (2 - 0.7) * 15) if int(100 - (x - 0.7) / (2 - 0.7) * 15) < 100 and int(
            100 - (x - 0.7) / (2 - 0.7) * 15) > 85 else 99 if x != 0 and int(100 - (x - 0.7) / (2 - 0.7) * 15) > 100 else 0
        # filters to remove unrealistic values
        temp_filter = lambda x: x if 30 < x < 50 else 0
        hr_filter = lambda x: x if 40 < x < 150 else 0

        result_dict = {}
        # calculate stress_score
        stress_arr = stress_model(features)
        # calculate DailyDetail
        features['spo2_100'] = apply_func_on(spo2_cal, features['spo2_mean'])
        features['T'] = apply_func_on(temp_filter, features['T'])
        features['hr_mean'] = apply_func_on(hr_filter, features['hr_mean'])
        features['stress'] = stress_arr
        # TODO : check if blood_pressure data is available
        features['blood_pressure'] = np.random.randint(85, 130, len(features['time']))
        if self.is_interpolate:
            # apply interpolation to relevant features
            features['spo2_mean'] = self._interp_zero(features['spo2_mean'])
            features['spo2_100'] = self._interp_zero(features['spo2_100'])
            features['T'] = self._interp_zero(features['T'])
            features['hr_mean'] = self._interp_zero(features['hr_mean'])
            features['hrv_mean'] = self._interp_zero(features['hrv_mean'])
        # set result dict
        result_dict["daily_detail_with_invalid"] = features
        result_dict["daily_detail"] = filter_valid(features)
        return result_dict

    @staticmethod
    def _interp_zero(x):
        """
        0値をNaNに置き換えて補間し、NaNを0に戻す
        Interpolate zero values by replacing them with NaN, then back to 0

        Args:
            x: 補間対象のデータ / Data to interpolate

        Returns:
            補間されたリスト / Interpolated list
        """
        return pd.Series(x).replace(0, np.NaN).interpolate(limit_direction='both').replace(np.NaN, 0).to_list()

    def calc_daily(self, features):
        from .common import linear_score_model, take_nonzero_mean
        # define the summarization functions and scoring functions
        take_nonzero_min = lambda x: 0 if np.all(np.array(x) == 0) else np.min(np.array(x,dtype=int)[np.nonzero(x)])
        take_nonzero_max = lambda x: 0 if np.all(np.array(x) == 0) else np.max(np.array(x,dtype=int)[np.nonzero(x)])
        take_nonzero_float = lambda x: 0.0 if np.all(np.array(x) == 0) else np.mean(np.array(x)[np.nonzero(x)], dtype=float)
        take_nonzero_float_min = lambda x: 0.0 if np.all(np.array(x) == 0) else np.min(np.array(x, dtype=float)[np.nonzero(x)])
        take_nonzero_float_max = lambda x: 0.0 if np.all(np.array(x) == 0) else np.max(np.array(x, dtype=float)[np.nonzero(x)])
        # Stress score, stress smaller than 15 is 100, stress bigger than 70 score is 15
        stress_health_score = lambda x: 0 if x == 0 else linear_score_model(x, (15, 100), (70, 0))
        # HR socre, take the min hr from hr series, when hr smaller than 50, hr_score is 100
        hr_score = lambda x: 0 if x == 0 else linear_score_model(x, (50, 100), (100, 50))

        # calculate Daily data
        daily_info = {}
        stress_mean = take_nonzero_mean(features['stress'])
        daily_info["health_hr"] = take_nonzero_mean(features['hr_mean'])
        daily_info["health_hr_min"] = take_nonzero_min(features['hr_mean'])
        daily_info["health_hr_max"] = take_nonzero_max(features['hr_mean'])
        daily_info["health_hrv"] = take_nonzero_mean(features['hrv_mean'])
        daily_info["health_hrv_min"] = take_nonzero_min(features['hrv_mean'])
        daily_info["health_hrv_max"] = take_nonzero_max(features['hrv_mean'])
        daily_info["health_stress"] = stress_mean
        daily_info["health_stress_min"] = take_nonzero_min(features['stress'])
        daily_info["health_stress_max"] = take_nonzero_max(features['stress'])
        daily_info["health_spo2"] = take_nonzero_mean(features['spo2_100'])
        daily_info["health_spo2_min"] = take_nonzero_float_min(features['spo2_100'])
        daily_info["health_spo2_max"] = take_nonzero_float_max(features['spo2_100'])
        daily_info["health_temperature"] = take_nonzero_float(features['T'])
        daily_info["health_temperature_min"] = take_nonzero_float_min(features['T'])
        daily_info["health_temperature_max"] = take_nonzero_float_max(features['T'])
        daily_info["health_blood_pressure"] = take_nonzero_mean(features['blood_pressure'])
        # health socre calculated by mean the stress score and hr score
        daily_info["health_score"] = int(np.mean([stress_health_score(stress_mean), hr_score(daily_info["health_hr"])]))
        return daily_info



def stress_model(features):
    from .common import linear_score_model, apply_func_on
    # These two features are used in calculate stress value
    lfhf_stress_score = lambda x: linear_score_model(10 * x, (10, 0), (80, 95))
    # as metioned in https://www.whoop.com/thelocker/member-averages-recovery-strain-sleep-hrv/
    # when hrv is bigger, age is small
    hrv_stress_score = lambda x: linear_score_model(x if x > 0 else 91, (40, 80), (90, 0))
    stress_score_filter = lambda x: linear_score_model(x, (0, 0), (100, 100))

    #         act = features['actigraph']
    #     stable_filter = lambda x: np.where(np.array(act) < 200, x, 0)
    # during sleep, the stress should have smaller value
    sleep_filter = lambda x, ratio: np.where(np.array(features['sleep']) > 0, x * ratio, x)

    hrv_score = apply_func_on(hrv_stress_score, sleep_filter(np.array(features['hrv_mean']), 1.5))
    features['hrv_stress'] = hrv_score

    #     lf_hf_stable = stable_filter(features['lf_hf'])
    if "lf_hf" in features.keys():
        lf_hf_stable = sleep_filter(np.array(features['lf_hf']), 0.5)
        # lf_hf_stable = features['lf_hf']
        lf_hf_stress = apply_func_on(lfhf_stress_score, lf_hf_stable)
        features['lf_hf'] = lf_hf_stress
        # if lf_hf is amost zero, then stress value doesn't affect by lf_hf, else it will influence stress value
        lower_part = lambda x: linear_score_model(x, (0, 0), (100, 40))
        upper_part = lambda x: linear_score_model(x, (0, 0), (100, 60))
        stress = np.array(apply_func_on(lower_part, lf_hf_stress)) + np.array(apply_func_on(upper_part, hrv_score))
        # stress = np.mean([0.8 * np.array(lf_hf_stress), 1.0 * np.array(hrv_score)], axis=0, dtype=int)
        features['stress'] = stress
        return apply_func_on(stress_score_filter, stress)
    else:
        return hrv_score
