from matplotlib import pyplot as plt

import SOXAI_SDK
import SOXAI_SDK.SOXAI_SDK_main as SOXAI_SDK_main
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

SOXAI_SDK_main.main(query_id="soxai_app_16", query_date=f"2023-12-22")
# for day in days:
#     try:
#         SOXAI_SDK.main(query_id="soxai_app_16", query_date=f"2023-09-{day:02}")
#     except:
#         continue

plt.show()