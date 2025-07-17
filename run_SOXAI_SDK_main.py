import os

from matplotlib import pyplot as plt

import SOXAI_SDK
import SOXAI_SDK.SOXAI_SDK_main as SOXAI_SDK_main
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# # # 1-min interval data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="soxai_app_16_with_1min", query_date=f"2024-09-18", models=['sleep', 'health', 'activity'], info='1min')
# # # 5-min interval data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2024-09-18", models=['sleep', 'health', 'activity'], info='5min')
# # mixing of 5-min 1-min interval data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="soxai_app_16_with_mix", query_date=f"2024-09-18", models=['sleep', 'health', 'activity'], info='mix')
# # G0 data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2024-10-02", models=['sleep', 'health', 'activity'], info='1min')

# raw_data_20250403031528
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2025-04-05", models=['sleep'], info='StartEndTime')

# plt.show()

# ids = ["JqVQUlKBlMTPnPi0yFKJKjAr3W82", "JeHidkPhbpSIHQV8QGAcO0f4lPE2"]
# flag = "latencyStartTime_rev"
# days = range(1,25)
# for id in ids:
#     for day in days:
#         try:
#             sleep_data, health_data, act_data  = SOXAI_SDK_main.main(query_id=id, query_date=f"2025-04-{day:02}", models=['sleep'], info=flag)
#             file = f'{id}_sleep_daily_info_20250527_{flag}.csv'
#             if not os.path.exists(file):
#                 output = {k: [sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#                 pd.DataFrame(output).to_csv(file, index=False)
#             else:
#                 pd_previous_file = pd.read_csv(file)
#                 output = {k: pd_previous_file[k].tolist() + [sleep_data['daily_info'][k]] for k in
#                           sleep_data['daily_info'].keys()}
#                 pd.DataFrame(output).to_csv(file, index=False)
#         except:
#             print("Error happens")
#             continue

# plt.show()
# sleep_data = SOXAI_SDK_main.main(query_id="soxai_app_233", query_date=f"2024-02-15")
# file = 'sleep_daily_info.csv'
# if not os.path.exists(file):
#     output = {k:[sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#     pd.DataFrame(output).to_csv(file, index=False)
# else:
#     pd_previous_file = pd.read_csv(file)
#     output = {k: pd_previous_file[k].tolist()+[sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#     pd.DataFrame(output).to_csv(file, index=False)


def run_model(ids, months, days, flag):
    for id in ids:
        file = f'debug_output/{id}_{flag}.csv'
        if os.path.exists(file):
            os.remove(file)
        for month in months:
            for day in days:
                try:
                    sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id=id,
                                                                            query_date=f"2025-{month:02}-{day:02}",
                                                                            models=['sleep'], info=flag)
                    if not os.path.exists(file):
                        output = {k: [sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
                        pd.DataFrame(output).to_csv(file, index=False)
                    else:
                        pd_previous_file = pd.read_csv(file)
                        output = {k: pd_previous_file[k].tolist() + [sleep_data['daily_info'][k]] for k in
                                  sleep_data['daily_info'].keys()}
                        pd.DataFrame(output).to_csv(file, index=False)
                except Exception as e:
                    print("Error happens:", e)
                    continue

flag = "new"

ids = ["JqVQUlKBlMTPnPi0yFKJKjAr3W82"]
months = range(4,5)
days = range(1,20)
run_model(ids, months, days, flag)

# ids = ["Lxpz3zuV6ggP2pF646suVfJ7qf83_20250716_040913"]
# months = range(7,8)
# days = range(5,10)
# run_model(ids, months, days, flag)
#
# ids = ["0GtGDfDHJqdy2f9YKhAwQ71Tw6a2-ymd"]
# months = range(7,8)
# days = range(14,16)
# run_model(ids, months, days, flag)
#
# ids = ["bX87Ul9dq8Vl522KP8zLl7hLLe83"]
# months = range(6,7)
# days = range(16,30)
# run_model(ids, months, days, flag)
#
# ids = ["VTYRhRFIpFNR3Pa1YrtoUgko2HN2"]
# months = range(7,8)
# days = range(3,4)
# run_model(ids, months, days, flag)
#
# ids = ["P0XabgsFNzfzkYXnQyYiLgG7T5k1"]
# months = range(6,7)
# days = range(16,23)
# run_model(ids, months, days, flag)


