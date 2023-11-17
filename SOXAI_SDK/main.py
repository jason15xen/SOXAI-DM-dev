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


def main():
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
    query_date = '2023-11-16'
    query_id = 'soxai_app_233_for_ahi'
    query_last_date = (pd.to_datetime(query_date) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    feature_list = get_influx_db_feature(f"demo_data/{query_id}.csv", [query_last_date, query_date], 540)
    features = feature_list[query_date]

    # Another example 
    # feature_list = get_influx_db_feature("demo_data/OZhZ0PH5ELQXvcHQGbFeTM3aV3H2.csv", [ '2023-02-22', '2023-02-23'], 540)
    # features = feature_list['2023-02-22']

    daily_info = {}
    # TODO: sleep processing time range is 0-24
    plot_data(data_process(features, 'feature'))
    sleep_data = data_process(features, 'sleep')
    plot_data(sleep_data)
    daily_info.update(sleep_data['daily_info'])
    print(sleep_data['detail'])

    # # TODO: health and activity processing time range is 0-24
    # health_data = data_process(features, 'health')
    # plot_data(health_data)
    # daily_info.update(health_data['daily_info'])

    # act_data = data_process(features, 'activity', user_info=None, is_activity_category=True)
    # print(act_data.keys())
    # print(act_data['detail'])
    # print(act_data['activity_category'])
    # plot_data(act_data)
    # daily_info.update(act_data['daily_info'])

    # daily_info['qol_score'] = int(
    #     np.mean([daily_info['sleep_score'], daily_info['activity_score'], daily_info['health_score']]))

    print(daily_info)
    # pd.DataFrame(health_data['detail']).plot(x='time',subplots=True,figsize=(12,8))
    plt.show()

    # time_filter_sleep = TimeFilterFeatures(is_sleep=True)
    # time_filter_not_sleep = TimeFilterFeatures(is_sleep=False)
    # process = FeaturesProcess()
    # sleep = SleepModel(sleep_latency=10)
    # activity = ActivityModel()
    # health = HealthModel()

    # sleep_pipeline = Pipeline([("process", process), ("time_filter", time_filter_sleep), ("sleep", sleep)])
    # activity_pipeline = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("activity", activity)])
    # health_pipeline = Pipeline([("process", process), ("time_filter", time_filter_not_sleep), ("health", health)])
    # qol = QolScoreModel()
    # model_union = FeatureUnion([('sleep_pipeline', sleep_pipeline), ('activity_pipeline', activity_pipeline), ('health_pipeline', health_pipeline)],)
    # qol_pipeline = Pipeline([("model_union", model_union), ("qol_score", qol)])
    # daily_info = qol_pipeline.fit_transform(features)

    # set_config(display='diagram')
    # qol_pipeline

    # with open('my_estimator.html', 'w') as f:  
    #     f.write(estimator_html_repr(qol_pipeline))
