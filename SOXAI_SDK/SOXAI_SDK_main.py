import os

from .common import get_influx_db_feature, data_process
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from .health_model import HealthModel
from .sleep_model import SleepModel
from .activity_model import ActivityModel
from sklearn.utils import estimator_html_repr
from sklearn import set_config
from .preprocessing import TimeFilterFeatures, FeaturesProcess
from .util.plot import plot_data
from sklearn.pipeline import Pipeline, FeatureUnion
from .qol_score_model import QolScoreModel


def main(query_id, query_date, models, info='default'):
    query_last_date = (pd.to_datetime(query_date) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    feature_list = get_influx_db_feature(f"demo_data/{query_id}.csv", [query_last_date, query_date], 540)
    features = feature_list[query_date]
    daily_info = {}

    sleep_data, health_data, act_data = {}, {}, {}

    debug_output_folder = 'debug_output'
    if not os.path.exists(debug_output_folder):
        os.makedirs(debug_output_folder)

    if 'sleep' in models:
        sleep_data = data_process(features, 'sleep')
        plot_data(sleep_data, title = f'{info}_sleep {query_id}_{query_date}')
        daily_info.update(sleep_data['daily_info'])
        plt.savefig(os.path.join(debug_output_folder, f'{info}_{query_id}_{query_date}_sleep.png'))
    if 'health' in models:
        health_data = data_process(features, 'health')
        plot_data(health_data, title = f'{info}_health {query_id}_{query_date}')
        daily_info.update(health_data['daily_info'])
        plt.savefig(os.path.join(debug_output_folder, f'{info}_{query_id}_{query_date}_health.png'))
    if 'activity' in models:
        act_data = data_process(features, 'activity', user_info=None, is_activity_category=True)
        plot_data(act_data, title = f'{info}_activity {query_id}_{query_date}')
        daily_info.update(act_data['daily_info'])
        plt.savefig(os.path.join(debug_output_folder, f'{info}_{query_id}_{query_date}_activity.png'))


    # plt.savefig(os.path.join(sleep_debug_output_folder, f'{query_id}_{query_date}_{debug_content}.png'))
    # plt.close('all')

    return sleep_data, health_data, act_data
