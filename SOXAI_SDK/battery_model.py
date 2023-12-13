import pandas as pd

def filter_discharging_curve(raw_data_df):
    raw_data_df['_time'] = pd.to_datetime(raw_data_df['_time'])

    # drop non-required row.
    raw_data_df = raw_data_df.drop(raw_data_df.index[raw_data_df['chg'] == 1])
    raw_data_df = raw_data_df.drop(raw_data_df.index[raw_data_df['battery'] < 3])
    raw_data_df = raw_data_df.drop(raw_data_df.index[pd.isna(raw_data_df['battery'])])

    time_diff = raw_data_df['_time'].diff().dt.total_seconds() / 60
    # separate into time continuous cluster.
    raw_data_df['group'] = (time_diff > 5).cumsum()
    count = raw_data_df.groupby('group')['_time'].count()
    raw_data_df['count'] = raw_data_df['group'].map(count)

    if len(raw_data_df) == 0:
        return None
    five_minute_point_per_day = int(60 * 24 / 5)
    max_group_value = max(raw_data_df['group'].to_list())

    battery_cluster_list = []
    for i in range(max_group_value):
        df_ = raw_data_df[raw_data_df['group'] == i]
        # filter by count.
        if len(df_) < five_minute_point_per_day:
            continue
        # print(df_['_time'].to_list()[0])
        list_ = df_['battery'].to_list()
        battery_cluster_list.append(list_)
    return battery_cluster_list
