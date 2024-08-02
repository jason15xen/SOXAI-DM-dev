import os

from matplotlib import pyplot as plt

import SOXAI_SDK
import SOXAI_SDK.SOXAI_SDK_main as SOXAI_SDK_main
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# file = 'sleep_daily_info_hmm_20240802.csv'
# if os.path.exists(file):
#     os.remove(file)
# days = range(1,25)
# for day in days:
#     try:
#         sleep_data = SOXAI_SDK_main.main(query_id="soxai_app_233", query_date=f"2024-02-{day:02}")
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

# user_id = "soxai_app_233"
user_id = '_tmp_Fho1qu3anmUncOp6H6xecMUapHh1_20240731020359'
sleep_data = SOXAI_SDK_main.main(query_id=user_id, query_date=f"2024-05-23")
plt.show()


# user_id = "soxai_app_233"
# user_id = '_tmp_Fho1qu3anmUncOp6H6xecMUapHh1_20240731020359'
# sleep_data = SOXAI_SDK_main.main(query_id=user_id, query_date=f"2024-05-23")
# file = 'sleep_daily_info.csv'
# if not os.path.exists(file):
#     output = {k:[sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#     pd.DataFrame(output).to_csv(file, index=False)
# else:
#     pd_previous_file = pd.read_csv(file)
#     output = {k: pd_previous_file[k].tolist()+[sleep_data['daily_info'][k]] for k in sleep_data['daily_info'].keys()}
#     pd.DataFrame(output).to_csv(file, index=False)