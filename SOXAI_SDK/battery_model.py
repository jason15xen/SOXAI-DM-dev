import pandas as pd
import numpy as np

default_battery_curve_sample = {
    "running_hours_array": [
        0, 0.8304000000000045, 2.2415999999999983, 3.361920000000005,
        4.5244800000000005, 6.184320000000003, 8.67456, 9.671040000000005,
        12.119999999999997, 13.863360000000004, 15.481920000000002,
        17.473919999999996, 19.009919999999997, 20.047679999999996,
        21.417599999999997, 22.62048, 23.907840000000004, 35.903040000000004,
        42.62688, 44.66112, 46.52832000000001, 50.804159999999996, 53.95776,
        56.282880000000006, 58.399680000000004, 60.640319999999996,
        62.010239999999996, 63.38016, 64.12704, 65.33088000000001, 66.74208,
        67.8624, 68.19456, 69.5232, 71.43263999999999, 72.51168000000001, 73.632,
        74.96064, 75.8736, 77.53344, 78.44736, 79.98240000000001, 80.89632, 82.8048,
        83.59392, 84.29952, 85.1712, 85.95936, 86.87232, 94.40448, 96
    ],
    "percent_calibration": [
        1.0, 0.99135, 0.97665, 0.96498, 0.95287, 0.93558, 0.90964, 0.89926, 0.87375,
        0.85559, 0.83873, 0.81798, 0.80198, 0.79117, 0.7769, 0.76437, 0.75096,
        0.62601, 0.55597, 0.53478, 0.51533, 0.47079, 0.43794, 0.41372, 0.39167,
        0.36833, 0.35406, 0.33979, 0.33201, 0.31947, 0.30477, 0.2931, 0.28964,
        0.2758, 0.25591, 0.24467, 0.233, 0.21916, 0.20965, 0.19236, 0.18284,
        0.16685, 0.15733, 0.13745, 0.12923, 0.12188, 0.1128, 0.10459, 0.09508,
        0.01662, 0.0
    ],
    "voltage_calibration": [
        4.14, 4.13, 4.12, 4.11, 4.1, 4.08, 4.06, 4.05, 4.03, 4.02, 4.01, 3.98, 3.95,
        3.94, 3.92, 3.91, 3.9, 3.84, 3.81, 3.8, 3.79, 3.77, 3.76, 3.75, 3.74, 3.73,
        3.72, 3.7194, 3.7146, 3.7098, 3.705, 3.7003, 3.6979, 3.6931, 3.6811, 3.6788,
        3.6716, 3.6668, 3.6596, 3.6549, 3.6525, 3.65, 3.6453, 3.6429, 3.6405, 3.631,
        3.6262, 3.6166, 3.5999, 3.3706, 3.2965
    ]
}


def battery_process(raw_data_df):
    return_dict = {}
    if raw_data_df is None:
        print('return sample')
        return_dict["bat_state"] = "nodata"
        running_hours_array, percent_calibration = restore_battery_curve([])
        return_dict["running_hours_array"] = running_hours_array
        return_dict["percent_calibration"] = percent_calibration
        return return_dict
    battery_cluster_filtered = filter_discharging_curve(raw_data_df)
    if battery_cluster_filtered == "abnormal":
        print('abnormal detected')
        return_dict["bat_state"] = "abnormal"
        return return_dict
    return_dict["bat_state"] = "normal"
    batter_dict = restore_battery_curve(battery_cluster_filtered)
    return_dict.update(batter_dict)
    return return_dict


def filter_discharging_curve(raw_data_df):
    if len(raw_data_df) == 0:
        return []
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

    min_length = 100
    group_list = raw_data_df['group'].to_list()
    if len(group_list) == 0:
        return []
    max_group_value = max(raw_data_df['group'].to_list())

    battery_cluster_list = []
    error_count = 0
    for i in range(max_group_value):
        df_ = raw_data_df[raw_data_df['group'] == i]
        if len(df_) <= min_length:
            continue
        list_ = df_['battery'].to_list()
        is_error = filter_battery_curve_by_threshold(list_)
        if is_error is True:
            error_count += 1
            continue
        if error_count >= 3:
            return "abnormal"
        battery_cluster_list.append(list_)
    # extract 3 long cluster.
    if len(battery_cluster_list) > 1:
        battery_cluster_list = sorted(battery_cluster_list, key=len, reverse=True)[:3]
    return battery_cluster_list


def restore_battery_curve(battery_cluster):
    """
    this function restores battery curve from past data by two cases.
    ⓵ full curve exist (4.1 ~ 3.5V) → interpolate one longest curve.
    ⓶ only partial curve exist → execute fitting by using 3 long curve.
    """
    if len(battery_cluster) == 0:
        print('return sample')
        return default_battery_curve_sample
    longest_cluster = battery_cluster[0]
    if longest_cluster[-1] <= 3.5 and longest_cluster[0] >= 4.1:
        # using one longest curve.
        battery_dict = interpolate_full_curve(longest_cluster)
        return battery_dict
    
    parameter_list_final = {}
    parameter_list_all = calculate_battery_curve_features(battery_cluster)
    # print(parameter_list_all)
    for key in parameter_list_all.keys():
        parameter_list = parameter_list_all[key]
        if len(parameter_list) > 0:
            if key == "max_voltage":
                parameter_list_final[key] = max(parameter_list)
            else:
                parameter_list_copy = np.array(parameter_list)
                if len(parameter_list_copy) == 3:
                    # outlier removal.
                    mean_value = np.mean(parameter_list_copy)
                    abs_value = np.abs(parameter_list_copy - mean_value)
                    parameter_list_copy = parameter_list_copy[abs_value < 0.0001]
                    # print(abs_value)
                    # print(parameter_list_copy)
                parameter_mean = np.mean(parameter_list_copy)
                parameter_list_final[key] = parameter_mean

    if parameter_list_final["max_voltage"] < 4:
        parameter_list_final["max_voltage"] = 4.1
    if "gradient_range_1" not in parameter_list_final.keys():
        return default_battery_curve_sample
    else:
        if "gradient_range_2" not in parameter_list_final.keys():
            parameter_list_final["gradient_range_2"] = parameter_list_final["gradient_range_1"] * 0.000255 / 0.000533
        if "gradient_range_3" not in parameter_list_final.keys():
            parameter_list_final["gradient_range_3"] = parameter_list_final["gradient_range_2"] * 0.001 / 0.000255
    # calculate regression curve from parameter.
    battery_dict = fitting_battery_function(parameter_list_final, default_battery_curve_sample["voltage_calibration"])
    return battery_dict

# if absolute value of gradient is large, inform caution.
def filter_battery_curve_by_threshold(battery_list):
    battery_list_copy = []
    battery_list_copy.extend(battery_list)
    battery_list_copy = np.array(battery_list_copy)
    battery_list_range_1_2 = battery_list_copy[battery_list_copy >= 3.68]
    if len(battery_list_range_1_2) > 50:
        gradient = (battery_list_range_1_2[-1] - battery_list_range_1_2[0]) / len(battery_list_range_1_2)
    else:
        return False
    gradient_threshold = -0.002
    if gradient < gradient_threshold:
        return True
    else:
        return False


def calculate_battery_curve_features(battery_cluster_list):
    return_dict = {
        "max_voltage": [],
        "gradient_range_1": [],
        "gradient_range_2": [],
        "gradient_range_3": []
    }
    for battery_list in battery_cluster_list:
        battery_list_copy = []
        battery_list_copy.extend(battery_list)
        battery_list_copy = np.array(battery_list_copy)
        # separate into each range.
        battery_list_range_1 = battery_list_copy[battery_list_copy >= 3.95]
        battery_list_range_2 = battery_list_copy[(battery_list_copy < 3.95) & (battery_list_copy >= 3.68)]
        battery_list_range_3 = battery_list_copy[battery_list_copy < 3.68]
        # calculate each parameters.
        return_dict["max_voltage"].append(max(battery_list_copy))
        if len(battery_list_range_1) > 50 and (battery_list_range_1[-1] - battery_list_range_1[0]) != 0:
            gradient_range_1 = (battery_list_range_1[-1] - battery_list_range_1[0]) / len(battery_list_range_1)
            return_dict["gradient_range_1"].append(gradient_range_1)
        if len(battery_list_range_2) > 50 and (battery_list_range_2[-1] - battery_list_range_2[0]) != 0:
            gradient_range_2 = (battery_list_range_2[-1] - battery_list_range_2[0]) / len(battery_list_range_2)
            return_dict["gradient_range_2"].append(gradient_range_2)
        if len(battery_list_range_3) > 50 and (battery_list_range_3[-1] - battery_list_range_3[0]) != 0:
            gradient_range_3 = (battery_list_range_3[-1] - battery_list_range_3[0]) / len(battery_list_range_3)
            return_dict["gradient_range_3"].append(gradient_range_3)
    return return_dict


def fitting_battery_function(parameter_list, voltage_list):
    print('fitting process')
    voltage_list = np.array(voltage_list)
    voltage_list = voltage_list[voltage_list <= parameter_list['max_voltage']]
    running_hours_array = []
    inflection_time_first = (3.95 - parameter_list["max_voltage"]) / parameter_list["gradient_range_1"]
    inflection_time_second = (3.68 - 3.95) / parameter_list["gradient_range_2"] + inflection_time_first
    for voltage in voltage_list:
        if voltage > 3.95:
            time_index = (voltage - parameter_list["max_voltage"]) / parameter_list["gradient_range_1"]
            hour =  time_index_hour_converter(time_index)
            running_hours_array.append(hour)
        elif voltage >= 3.68:
            time_index = (voltage - 3.95) / parameter_list["gradient_range_2"] + inflection_time_first
            hour =  time_index_hour_converter(time_index)
            running_hours_array.append(hour)
        else:
            time_index = (voltage - 3.68) / parameter_list["gradient_range_3"] + inflection_time_second
            hour = time_index_hour_converter(time_index)
            running_hours_array.append(hour)
    percent_calibration = create_percent_calibration(running_hours_array)
    return {
        "voltage_calibration": voltage_list,
        "running_hours_array": running_hours_array,
        "percent_calibration": percent_calibration
    }


def interpolate_full_curve(battery_curve):
    """
    ⓵ voltage increase during charging → replace by before value.
    ⓶ same value group → replace by decrease linearly.
    """
    print('interpolate process')
    # ⓵ process
    battery_curve_copy = []
    battery_curve_copy.extend(battery_curve)
    battery_curve_copy = np.array(battery_curve_copy)
    for i in range(1, len(battery_curve_copy)):
        if battery_curve_copy[i] - battery_curve_copy[i-1] > 0:
            battery_curve_copy[i] = battery_curve_copy[i-1]
    unique_value_list = sorted(np.unique(battery_curve_copy), reverse=True)

    # ⓶ process
    battery_curve_new = []
    for j in range(len(unique_value_list)-1):
        unique_value = unique_value_list[j]
        unique_list = battery_curve_copy[battery_curve_copy == unique_value]
        gradient = (unique_value_list[j] - unique_value_list[j+1]) / len(unique_list)
        add_list = []
        for k in range(len(unique_list)):
            add_list.append(unique_value - gradient*k)
        battery_curve_new.extend(add_list)
        if j == len(unique_value_list)-2:
            last_gradient = gradient
    l = 0
    while battery_curve_new[-1] > 3.2965:
        l += 1
        last_value = battery_curve_new[-1]
        battery_curve_new.append(last_value - last_gradient*l)
    
    running_hours_array = []
    for voltage in default_battery_curve_sample["voltage_calibration"]:
        time_index = index_of_the_nearest(battery_curve_new, voltage)
        hour = time_index_hour_converter(time_index)
        running_hours_array.append(hour)
    percent_calibration = create_percent_calibration(running_hours_array)
    return {
        "voltage_calibration": default_battery_curve_sample["voltage_calibration"],
        "running_hours_array": running_hours_array,
        "percent_calibration": percent_calibration
    }


def index_of_the_nearest(data, value):
    index = np.argmin(np.abs(np.array(data) - value))
    return index


def create_percent_calibration(running_hours_array):
    percent_calibration = []
    max_hour = running_hours_array[-1]
    for item in running_hours_array:
        percent_calibration.append(1 - item/max_hour)
    return percent_calibration

# time_index is per 5min.
def time_index_hour_converter(time_index):
    hour = time_index * 5 / 60
    return hour
