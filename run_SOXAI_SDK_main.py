import os

from matplotlib import pyplot as plt

import SOXAI_SDK
import SOXAI_SDK.SOXAI_SDK_main as SOXAI_SDK_main
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# sleep_data = SOXAI_SDK_main.main(query_id="B85lUnOLvER6akF642zJclA5IM72", query_date=f"2024-08-13")
sleep_data = SOXAI_SDK_main.main(query_id="gmTVQTWrlddTV4af0GqOvhealzq2", query_date=f"2024-09-21")
sleep_data = SOXAI_SDK_main.main(query_id="gmTVQTWrlddTV4af0GqOvhealzq2", query_date=f"2024-09-22")
sleep_data = SOXAI_SDK_main.main(query_id="gmTVQTWrlddTV4af0GqOvhealzq2", query_date=f"2024-09-23")

# days = range(1,25)
# for day in days:
#     try:
#         sleep_data = SOXAI_SDK_main.main(query_id="soxai_app_233", query_date=f"2024-02-{day:02}")
#         file = 'sleep_daily_info_20240917_sleep_model.csv'
#         if not os.path.exists(file):
#             output = {k: [sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#             pd.DataFrame(output).to_csv(file, index=False)
#         else:
#             pd_previous_file = pd.read_csv(file)
#             output = {k: pd_previous_file[k].tolist() + [sleep_data['daily_info'][k]] for k in
#                       sleep_data['daily_info'].keys()}
#             pd.DataFrame(output).to_csv(file, index=False)
#     except:
#         continue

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