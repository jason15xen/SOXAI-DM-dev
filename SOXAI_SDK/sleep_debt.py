from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import traceback


def summarize_dict(chart_data, ignore_zero=False):
    """
    Summarize data for a given list of numbers (e.g., sleep times).

    Parameters:
    - chart_data: List of numerical data.
    - ignore_zero: If True, zero values are excluded from the calculations.

    Returns:
    - A dictionary containing summary statistics (sum, average, count, etc.)
    """
    if ignore_zero:
        chart_data = pd.Series(chart_data).replace(0, np.nan).to_list()

    is_all_none = np.all(pd.isnull(chart_data))
    np_chart_data = np.array(chart_data, dtype=float)

    summary_info = {
        "sum": np.nansum(np_chart_data) if not is_all_none else 0,
        "avg": np.nanmean(np_chart_data) if not is_all_none else 0,
        "count": np.sum(~np.isnan(np_chart_data)) if not is_all_none else 0,
        "max": np.nanmax(np_chart_data) if not is_all_none else 0,
        "max_index": np.argmax(np_chart_data) if not is_all_none else 0,
        "min": np.nanmin(np_chart_data) if not is_all_none else 0,
        "min_index": np.argmin(np_chart_data) if not is_all_none else 0,
    }
    return summary_info


def calc_sleep_debt_sync(sync_client, uid, date, write=True):
    """
    Calculate the sleep debt for a user based on their sleep data.

    Parameters:
    - sync_client: Firestore client instance (firebase_admin.firestore.client())
    - uid: User ID for which sleep debt is being calculated
    - date: Date in 'YYYY-MM-DD' format to calculate the sleep debt for
    - write: If True, the calculated sleep debt will be written back to Firestore

    Returns:
    - sleep_debt: The calculated sleep debt (or 'N/A' if insufficient data)
    """
    try:

        start_day_time = datetime(
            int(date[:4]), int(date[5:7]), int(date[8:])
        ) - timedelta(days=14)
        day_list = []
        for i in range(15):
            add_day_time = start_day_time + timedelta(days=i)
            day_list.append(add_day_time.strftime("%Y-%m-%d"))

        docs_ref = {}
        for day in day_list:
            docs = sync_client.document(f"{uid}/{day}").get()
            docs_ref[day] = docs

        main_data = {
            "sleep_n1_time": [],
            "sleep_n2_time": [],
            "sleep_n3_time": [],
            "sleep_nap_time": [],
            "sleep_rem_time": [],
            "sleep_total_time": [],
        }

        for day in day_list:
            if (
                docs_ref[day] is None
                or not docs_ref[day].exists
                or "daily_info" not in docs_ref[day].to_dict().keys()
            ):
                continue
            docs = docs_ref[day].to_dict()
            for key in main_data.keys():
                if key == "sleep_total_time" and key in docs.keys():
                    main_data[key].append(docs[key])
                elif key in docs["daily_info"].keys():
                    # zero value changed to 0.
                    (
                        main_data[key].append(docs["daily_info"][key]["0"])
                        if docs["daily_info"][key]["0"]
                        else main_data[key].append(None)
                    )
                else:
                    main_data[key].append(None)

        is_enough_data = summarize_dict(main_data["sleep_total_time"])["count"] > 10

        # print('try to calculate sleep debt with data: ', main_data)

        # will return None if there is not enough data.
        sleep_debt = "N/A"
        if is_enough_data:
            sleep_n1_time_avg = summarize_dict(main_data["sleep_n1_time"])["avg"]
            sleep_n2_time_avg = summarize_dict(main_data["sleep_n2_time"])["avg"]
            sleep_n3_time_avg = summarize_dict(main_data["sleep_n3_time"])["avg"]
            sleep_rem_time_avg = summarize_dict(main_data["sleep_rem_time"])["avg"]
            sleep_nap_time_avg = summarize_dict(main_data["sleep_nap_time"])["avg"]

            # nap time is easily be None, so summarize_dict will return None.
            summary_data = (
                sleep_n1_time_avg
                + sleep_n2_time_avg
                + sleep_n3_time_avg
                + sleep_rem_time_avg
                + sleep_nap_time_avg
            )

            sleep_debt = -round((-2 / 3) * summary_data + 360)

        if write:
            sync_client.collection(uid).document(date).set(
                {
                    "daily_info": {
                        "sleep_debt": {"0": sleep_debt},
                    }
                },
                merge=True,
            )

        return sleep_debt
    except Exception:
        print(f"Error calculating sleep debt: {traceback.format_exc()}")
        return "Error"


# # Example usage (if this file is being run directly)
# if __name__ == "__main__":
#     # Setup Firebase (ensure Firebase has been initialized beforehand)
#     cred = credentials.Certificate(
#         "sdk.json"
#     )
#     firebase_admin.initialize_app(cred)
#     db = firestore.client()

#     # Example usage of the function
#     uid = "soxai_app_8"
#     date = "2025-02-23"  # Example date
#     print(calc_sleep_debt_sync(db, uid, date))
