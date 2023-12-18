import pandas as pd

def battery_process(raw_data_df):
    battery_cluster_filtered = filter_discharging_curve(raw_data_df)
    if battery_cluster_filtered == "abnormal":
        return {"bat_state": "abnormal"}
    battery_curve = fitting_battery_curve(battery_cluster_filtered)
    return


def fitting_battery_curve(battery_cluster_list):
    parameter_list_all = []
    for battery_cluster in battery_cluster_list:
        parameter_list = fitting_by_curve(battery_cluster)
        parameter_list_all.append(parameter_list)
    # calculate mean of parameter_list_all.
    parameter_list_final =
    # calculate regression curve.

    return 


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
    five_minute_point_per_four_hours = int(10 * 24 / 5)
    max_group_value = max(raw_data_df['group'].to_list())

    battery_cluster_list = []
    error_count = 0
    for i in range(max_group_value):
        df_ = raw_data_df[raw_data_df['group'] == i]
        # filter by count.
        if len(df_) < five_minute_point_per_four_hours:
            continue
        # print(df_['_time'].to_list()[0])
        list_ = df_['battery'].to_list()
        if not filter_battery_cluster_by_gradient(list_, five_minute_point_per_four_hours):
            error_count += 1
            continue
        if error_count >= 3:
            return "abnormal"
        battery_cluster_list.append(list_)
    # extract 3 long cluster.
    if len(battery_cluster_list) > 3:
        battery_cluster_list = sorted(battery_cluster_list, key=len, reverse=True)[:3]
    return battery_cluster_list

# if absolute value of gradient is high, inform caution.
def filter_battery_cluster_by_gradient(battery_list, list_range):
    gradient = (battery_list[list_range] - battery_list[0]) / (5 * list_range)
    # threshold is decided by user's error data.
    gradient_threshold = -0.0004
    if gradient < gradient_threshold:
        return False
    else:
        return True
