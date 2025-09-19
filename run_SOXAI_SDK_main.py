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
sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2025-04-17", models=['sleep'], info='StartEndTime')
sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2025-04-19", models=['sleep'], info='StartEndTime')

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