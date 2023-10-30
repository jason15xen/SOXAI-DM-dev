import httpx
import datetime
import pandas as pd

# Download and save train data.
def create_train_data(downloads_train_data=True, downloads_raw_data=True):
    api_url = "https://soxai-firebase.df.r.appspot.com/api/login"
    response = httpx.post(
        url=api_url,
        json={
            "email": "test@soxai.co.jp",
            "password": "Asdf#(39",
            "returnSecureToken": True
        }
    )
    id_token = response.json()['idToken']
    if downloads_train_data:
        download_firestore_data("train", id_token)
    train_df = pd.read_csv("ML_data/activity_record.csv")
    df_uid_list = train_df['uid'].to_list()
    uid_list = []
    for uid in df_uid_list:
        if uid not in uid_list:
            uid_list.append(uid)
    # print(uid_list)
    if downloads_raw_data:
        for uid in uid_list:
            download_firestore_data("raw", id_token, uid)
    td_15_min = datetime.timedelta(minutes=15)
    df_dict = {}
    tz_info = datetime.timezone(datetime.timedelta(minutes=540))
    iso_time_str = lambda df_series: df_series.apply(
        lambda d: pd.Timestamp(d, tz=datetime.timezone.utc).replace(microsecond=0).tz_convert(tz_info).isoformat())
    for uid in uid_list:
        temp_df = pd.read_csv(f"ML_data/user_data/{uid}.csv")
        temp_df['_time'] = iso_time_str(temp_df['_time'])
        df_dict[uid] = temp_df
    cols = ['id', 'label', '_time', 'act_mlc']
    original_df = pd.DataFrame(index=[], columns=cols)
    id = 0
    for i in range(len(train_df.index)):
        start_time = pd.Timestamp(train_df['start_time'][i])
        # G1 ring updated time.
        if start_time <= pd.Timestamp("20230808 00:00:00+09:00"):
            continue
        end_time = pd.Timestamp(train_df['end_time'][i])
        if end_time - start_time < td_15_min:
            continue
        query_str = "_time >= \'" + start_time.isoformat() + "\' & _time <= \'" + end_time.isoformat() + "\' "
        print(query_str)
        uid = train_df['uid'][i]
        df_copy = df_dict[uid].query(query_str).copy()
        df_copy['label'] = train_df['type'][i]
        df_copy['id'] = id
        df_copy_new = df_copy[['id', 'label', '_time', 'act_mlc']]
        original_df = pd.concat([original_df, df_copy_new])
        id += 1
    original_df.to_csv('ML_data/train.csv')


def download_firestore_data(data_type, id_token, uid=None):
    if data_type == "train":
        api_url = f"https://soxai-firebase.df.r.appspot.com/api/ActivityTraining"
        file_path = "ML_data/activity_record.csv"
    elif data_type == "raw":
        api_url = f"https://soxai-firebase.df.r.appspot.com/api/RawData/{uid}"
        file_path = f"ML_data/user_data/{uid}.csv"
    response = httpx.get(
        url=api_url,
        headers={
            "authorization": f"Bearer {id_token}"
        },
        timeout=100
    )
    text = response.text
    file = open(file_path, "w")
    file.write(text)
    file.close()
