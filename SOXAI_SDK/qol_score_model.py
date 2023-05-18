from sklearn.base import RegressorMixin, BaseEstimator
import numpy as np


class QolScoreModel(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.qol_score = None
        self.daily_info = None

    def fit(self, features_list, y=None):
        self.daily_info = {}
        # return data only related to daily_info of each model.
        self.daily_info.update(features_list[1])
        self.daily_info.update(features_list[3])
        self.daily_info.update(features_list[5])
        self.daily_info['qol_score'] = int(np.mean([features_list[1]['sleep_score'], features_list[3]['activity_score'], features_list[5]['health_score']]))
        return self

    def transform(self, features_list, y=None):
        return self.daily_info
