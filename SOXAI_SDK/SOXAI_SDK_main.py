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


def main(query_id, query_date):
    # db_raw_data = pd.read_csv("demo_data/include_invalid.csv")
    # # db_raw_data = db_raw_data.query('time>=\'2022-10-27 11:00:00+0000\' and time<\'2022-10-28 14:00:00+0000\'')
    # db_raw_data = db_raw_data.query('time>=\'2022-11-17 11:00:00+0000\' and time<\'2022-11-18 14:59:00+0000\'')
    # db_raw_data = change_to_local_time(db_raw_data)
    # # db_raw_data['wearing'] = 1
    # # db_raw_data['sleep_f'] = 1
    # features = convert_to_ML_feature(db_raw_data)

    # New influx db data preprocessing
    # time_zone_mins = 540
    # db_raw_data = pd.read_csv("demo_data/soxai_app_233.csv")
    # df = pd.DataFrame(convert_to_ML_feature(db_raw_data, influx_db=True))
    # df = change_to_local_time(df, time_zone_mins)
    # df_list = spilt_df_with_day_list(df, ['2023-01-31', '2023-02-01'], time_zone_mins)
    # print(df_list['2023-01-31'].head())
    # features = df_list['2023-01-31'].to_dict('list')

    # New influx db data preprocessing with one function, please download the csv file from influx db first
    # query_id = '_tmp_soxai_app_233_20230726135051'
    # query_date = '2023-07-26'
    query_last_date = (pd.to_datetime(query_date) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    feature_list = get_influx_db_feature(f"demo_data/{query_id}.csv", [query_last_date, query_date], 540)
    features = feature_list[query_date]

    daily_info = {}
    # TODO: sleep processing time range is 0-24
    # plot_data(data_process(features, 'feature'))
    sleep_data = data_process(features, 'sleep')
    plot_data(sleep_data, title = f'{query_id}_{query_date}')
    # sleep_data = data_process(features, 'feature')
    # plot_data(sleep_data, title=f'{query_id}_{query_date}')

    sleep_debug_output_folder = 'sleep_debug_output'
    debug_content = 'sleep_awake'
    if not os.path.exists(sleep_debug_output_folder):
        os.makedirs(sleep_debug_output_folder)
    plt.savefig(os.path.join(sleep_debug_output_folder, f'{query_id}_{query_date}_{debug_content}.png'))
    plt.close('all')

    daily_info.update(sleep_data['daily_info'])
    print(sleep_data['detail'])
    print(sleep_data['daily_info'])
    return sleep_data
