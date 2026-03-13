import os
import numpy as np
from matplotlib import pyplot as plt

import SOXAI_SDK
from SOXAI_SDK.common import get_influx_db_feature, data_process, linear_score_model, apply_func_on
from SOXAI_SDK.preprocessing import FeaturesProcess, TimeFilterFeatures
from sklearn.pipeline import Pipeline
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# Debug: OGR0eOrBEqTRg8gg3tqs7J1YzsQ2  2026-03-11 / 2026-03-12
# ============================================================
UID   = "OGR0eOrBEqTRg8gg3tqs7J1YzsQ2"
CSV   = f"demo_data/raw_{UID}_20260311-20_to_20260312-20.csv"
DATES = ["2026-03-11", "2026-03-12"]

feature_list = get_influx_db_feature(CSV, DATES, 540)

for query_date in DATES:
    if query_date not in feature_list:
        print(f"\n[{query_date}] No data in CSV.")
        continue

    features = feature_list[query_date]
    print(f"\n{'='*60}")
    print(f" Date: {query_date}")
    print(f"{'='*60}")

    # --- run health model ---
    health_data = data_process(features, 'health')
    di = health_data['daily_info']
    print("\n[daily_info]")
    for k, v in di.items():
        print(f"  {k}: {v}")

    stress_arr = health_data['detail'].get('stress', [])
    print(f"\n[stress detail array] len={len(stress_arr)}")
    if stress_arr:
        zeros = sum(1 for v in stress_arr if v == 0)
        print(f"  stress=0 count : {zeros} / {len(stress_arr)}")
        print(f"  stress range   : min={min(stress_arr)}, max={max(stress_arr)}")
        print(f"  first 12 values: {stress_arr[:12]}")

    # --- trace stress internals on day-filtered features ---
    process  = FeaturesProcess(interval_time=5)
    tf       = TimeFilterFeatures('day')
    pipe     = Pipeline([("p", process), ("tf", tf)])
    raw_f    = pipe.fit_transform(features)
    if raw_f is None:
        print("  [warn] no features after time-filter")
        continue

    hrv   = np.array(raw_f['hrv_mean'])
    lf_hf = np.array(raw_f.get('lf_hf', []))
    sleep = np.array(raw_f['sleep'])

    sleep_filter       = lambda x, ratio: np.where(sleep > 0, x * ratio, x)
    hrv_stress_score   = lambda x: linear_score_model(x if x > 0 else 91, (40, 80), (90, 1))
    lfhf_stress_score  = lambda x: linear_score_model(10 * x, (10, 0), (80, 95))
    upper_part         = lambda x: linear_score_model(x, (0, 0), (100, 60))
    lower_part         = lambda x: linear_score_model(x, (0, 0), (100, 40))

    hrv_scaled  = sleep_filter(hrv, 1.5)
    hrv_score   = np.array(apply_func_on(hrv_stress_score, hrv_scaled))
    upper_scores = np.array(apply_func_on(upper_part, hrv_score))

    print(f"\n[hrv_stress debug]")
    print(f"  hrv raw    (first 12): {hrv[:12].tolist()}")
    print(f"  hrv scaled (first 12): {hrv_scaled[:12].tolist()}")
    print(f"  hrv_score  (first 12): {hrv_score[:12].tolist()}")
    print(f"  upper_part (first 12): {upper_scores[:12].tolist()}")
    print(f"  upper_part=0 count   : {np.sum(upper_scores == 0)}/{len(upper_scores)}")

    if len(lf_hf) > 0:
        lf_hf_scaled = sleep_filter(lf_hf, 0.5)
        lf_hf_stress = np.array(apply_func_on(lfhf_stress_score, lf_hf_scaled))
        lower_scores = np.array(apply_func_on(lower_part, lf_hf_stress))
        stress_combined = lower_scores + upper_scores

        print(f"\n[lf_hf debug]")
        print(f"  lf_hf raw    (first 12): {lf_hf[:12].tolist()}")
        print(f"  lf_hf scaled (first 12): {lf_hf_scaled[:12].tolist()}")
        print(f"  lf_hf_stress (first 12): {lf_hf_stress[:12].tolist()}")
        print(f"  lower_part   (first 12): {lower_scores[:12].tolist()}")
        print(f"  stress(lower+upper first 12): {stress_combined[:12].tolist()}")
        print(f"  stress_combined=0 count: {np.sum(stress_combined == 0)}/{len(stress_combined)}")

        zero_idx = np.where(stress_combined == 0)[0]
        if len(zero_idx) > 0:
            print(f"\n  [stress=0 root cause — first 5 examples]")
            for idx in zero_idx[:5]:
                print(f"    t={raw_f['time'][idx]}  "
                      f"hrv={hrv[idx]:.1f} scaled={hrv_scaled[idx]:.1f} "
                      f"hrv_score={hrv_score[idx]} upper={upper_scores[idx]}  |  "
                      f"lf_hf={lf_hf[idx]:.3f} scaled={lf_hf_scaled[idx]:.3f} "
                      f"lf_hf_stress={lf_hf_stress[idx]} lower={lower_scores[idx]}")
    else:
        print(f"\n  [note] lf_hf not present — stress = hrv_score only")

plt.show()

# # # 1-min interval data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="soxai_app_16_with_1min", query_date=f"2024-09-18", models=['sleep', 'health', 'activity'], info='1min')
# # # 5-min interval data
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="JqVQUlKBlMTPnPi0yFKJKjAr3W82", query_date=f"2024-09-18", models=['sleep', 'health', 'activity'], info='5min')
# sleep_data, health_data, act_data = SOXAI_SDK_main.main(query_id="raw_OGR0eOrBEqTRg8gg3tqs7J1YzsQ2_20260311-20_to_20260312-20", query_date=f"2026-03-12", models=['health'], info='5min')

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