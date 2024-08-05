import os

from matplotlib import pyplot as plt

import SOXAI_SDK
import SOXAI_SDK.SOXAI_SDK_main as SOXAI_SDK_main
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

sleep_data = SOXAI_SDK_main.main(query_id="_tmp_Fho1qu3anmUncOp6H6xecMUapHh1_20240731020359", query_date=f"2024-05-23")
# sleep_data = SOXAI_SDK_main.main(query_id="raw_data_20240726064122", query_date=f"2024-04-01")

# days = range(1,25)
# for day in days:
#     try:
#         sleep_data = SOXAI_SDK_main.main(query_id="soxai_app_233", query_date=f"2024-02-{day:02}")
#         file = 'sleep_daily_info_20240801_old.csv'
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