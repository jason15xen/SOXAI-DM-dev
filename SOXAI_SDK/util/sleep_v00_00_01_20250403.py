import numpy as np
import math
from datetime import timedelta
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
import pandas as pd
import datetime
from BaselineRemoval import BaselineRemoval
import skfuzzy as fuzz
import torch
from torch import nn
from importlib import resources

def next_cycle_fn(last_REM_idx, y_length, trip_length, sample_interval = 5):
    '''Find the farthest possible end index of the current cycle.

        Args:
            last_REM_idx (int): the start index of the previous cycle relative to the entire trip.
            y_length (int): the length (duration) of the previous cycle.
            trip_length (int): the length (duration) of the entire trip.
            sample_interval (int): The sampling frequency of the SOXAI data in minutes.
        Returns:
            last_REM (int): the new start index of the current cycle relative to the entire trip.
            next_cycle (int): the estimated end index of the current cycle.
            state (int): a flag to indicate whether the current cycle is the last in the trip.
    '''

    state = 1  # flag
    last_REM = last_REM_idx + y_length  # last REM position in the trip
    limits = [last_REM + int(70 / sample_interval), last_REM + int(110 / sample_interval)]  # possible interval for cycle end

    condition1 = limits[0] >= trip_length
    condition2 = limits[1] >= trip_length

    if condition1 or condition2:
        next_cycle = trip_length
        state = 0  # flag, end the trip
        return last_REM, next_cycle, state

    else:
        next_cycle = limits[1]

        if 0 < trip_length - next_cycle < int(70 / sample_interval) - int(10/sample_interval):
            next_cycle = trip_length
            state = 0  # flag, end the trip

        return last_REM, next_cycle, state


def get_stages(label_light, label_REM, label_deep, y):
    '''Get the sequence of stages according to SOXAI labeling.

        Args:
            label_light(int): the label for light stage from fuzzy c-means clustering.
            label_REM(int): the label for REM stage from fuzzy c-means clustering.
            label_deep(int): the label for deep stage from fuzzy c-means clustering.
            y (list): the list of stages in terms of fuzzy c-means clustering labelling.
        Returns:
            y_soxai(list): the list of stages in terms of our conventional SOXAI labelling.
    '''

    labels_KMEANS = {label_light: 'light', label_REM: 'REM', label_deep: 'deep', 4: 'wake'}
    labels_soxai = {'light': 2, 'REM': 0, 'deep': 3, 'wake': -1}
    y_stages = [labels_KMEANS[yi] for yi in y]
    y_soxai = [labels_soxai[yi] for yi in y_stages]
    return y_soxai


def trim_fn(y, label_REM, state, sample_interval = 5):
    '''Trim the sequence of stages to the farthest REM state,
        while maintaining an acceptable cycle length.

        Args:
            y(list): the list of stages in terms of fuzzy c-means clustering labelling.
            label_REM (int): the label for REM stage from fuzzy c-means clustering.
            state (int):  a flag to indicate whether the current cycle is the last in the trip.
            sample_interval (int): The sampling frequency of the SOXAI data in minutes.
        Returns:
            y (list): the trimmed list of stages, ensuring the last stage is REM.
            cnt (int): a flag to indicate whether the cycle length is acceptable (between 70 and 110 minutes).

    '''

    if not state:  # Flag raised in last cycle (no need to trim)
        return y, 0

    y_test = y.copy()
    while label_REM != y_test[-1]:
        del y_test[-1]  # Ensure that the cycle ends in a REM stage

    if len(y_test) * sample_interval >= 70:  # New trimmed cycle is still >= 70 minutes (minimum required cycle length)
        cnt = 0
        return y_test, cnt

    else:
        cnt = 1  # Flag raised to expand cycle length beyond 110 minutes
        return y, cnt


def predict_y(cycle):
    '''Predict the sleep stage sequence using fuzz c-means clustering.
        In this case, 3 clusters are used, for REM, light, deep.

        Args:
            cycle (pd.DataFrame): the current cycle's data, which includes HR information.
        Returns:
            y (list): the list of stages in terms of fuzzy c-means clustering labelling.
            u (np.array): a 3xn array denoting the membership probability for each stage in each window.
    '''

    np_data = np.array(cycle[['hr_mean']])
    clusters = 3
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(np_data.T, clusters,
                                                 2, error=0.005,
                                                 maxiter=1000, init=None)
    y = np.argmax(u, axis=0)
    return list(y), u


def predict_y_last(last_cycle):
    '''Predict the sleep stage sequence using fuzz c-means clustering.
        In this case, 2 clusters are used when the sleep trip <= 45 minutes,
        for light and deep only.

        Args:
            last_cycle (pd.DataFrame): the current cycle's data, which includes HR information.
        Returns:
            y (list): the list of stages in terms of fuzzy c-means clustering labelling.
            u (np.array): a 3xn array denoting the membership probability for each stage in each window.
    '''

    np_data = np.array(last_cycle[['hr_mean']])
    clusters = 2
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(np_data.T, clusters,
                                                 2, error=0.005,
                                                 maxiter=1000, init=None)
    y = np.argmax(u, axis=0)
    return list(y), u


def find_labels(y, cycle, first_cycle):
    '''Using Yamamoto-sensei's theory, we label the clusters.

        Args:
            y (list): the list of stages in terms of fuzzy c-means clustering labelling.
            cycle (pd.DataFrame): the current cycle's data, which includes HR and HRV information.
            first_cycle (int): A flag to indicate whether we are dealing with the first cycle in a trip, or subsequent cycles.
        Returns:
            label_light(int): the label for light stage from fuzzy c-means clustering.
            label_REM(int): the label for REM stage from fuzzy c-means clustering.
            label_deep(int): the label for deep stage from fuzzy c-means clustering.
    '''

    hr_data = list(cycle['hr_mean'])
    hrv_data = list(cycle['hrv_mean'])

    clusters = 3
    hr_mean = [0] * clusters
    hr_mean_n = [0] * clusters
    hrv_mean = [0] * clusters
    hrv_mean_n = [0] * clusters

    for k in range(len(y)):
        hr_mean[y[k]] += hr_data[k]
        hr_mean_n[y[k]] += 1
        hrv_mean[y[k]] += hrv_data[k]
        hrv_mean_n[y[k]] += 1
    for j in range(clusters):
        hr_mean[j] = hr_mean[j] / hr_mean_n[j] if hr_mean_n[j] > 0 else 0
        hrv_mean[j] = hrv_mean[j] / hrv_mean_n[j] if hrv_mean_n[j] > 0 else 0

    if first_cycle:
        # Always start with light state for first cycle (99.4% chance​):
        label_light = y[0]
        # Under Yamamoto-sensei's theory, we should use hr to distinguish between REM and deep
        possible_REM = [i for i, value in enumerate(hr_mean) if value == max(hr_mean[:label_light] + hr_mean[label_light + 1:])]        
        label_REM = [i for i in possible_REM if i != label_light][0]
        label_deep = [xi for xi in list(range(clusters)) if xi != label_light and xi != label_REM][0]

    else:
        # Always start with REM state for following cycles (previous cycle was trimmed to ensure starting REM stage):
        label_REM = y[0]
        # Under Yamamoto-sensei's theory, we should use hrv to distinguish between light and deep
        possible_light = [i for i, value in enumerate(hrv_mean) if value == max(hrv_mean[:label_REM] + hrv_mean[label_REM + 1:])]
        if not possible_light:
            raise ValueError("No valid light stage found. The possible_light list is empty.")
        label_light = [i for i in possible_light if i != label_REM][0]
        label_deep = [xi for xi in list(range(clusters)) if xi != label_light and xi != label_REM][0]

    return label_REM, label_light, label_deep

def assign_n1(stages):
    '''Assign n1 values to each stage in the sleep cycle.
    '''
    stage_array = np.array(stages)
    condition = ((stage_array[:-1]==-1)&(stage_array[1:]==2))|((stage_array[:-1]==0)&(stage_array[1:]==2))
    n1_index = np.where(condition)[0]+1
    stage_array[n1_index] = 1
    stage_array[0] = 1
    return stage_array.tolist()


class sleep_stage_whole_night:
    def __init__(self, sleep_features, sleep_awake_label, sample_interval):
        self.sleep_features = sleep_features
        self.sleep_awake_label = sleep_awake_label
        self.sample_interval = sample_interval

    def fit(self):
        sample_interval = self.sample_interval
        sleep_trip_start = [0] + [i for i in range(1, len(self.sleep_awake_label)) if
                                  self.sleep_awake_label[i - 1] == -1 and self.sleep_awake_label[i] == 10]
        sleep_trip_start.append(len(self.sleep_awake_label))
        sleep_trip_end = [i for i in range(len(self.sleep_awake_label) - 1) if
                          self.sleep_awake_label[i] == 10 and self.sleep_awake_label[i + 1] == -1] + [len(self.sleep_awake_label) - 1]

        HRvs = [data[0] for data in self.sleep_features]
        HRs = [data[1] for data in self.sleep_features]

        # Initialize variables
        labels_soxai = {'light': 2, 'REM': 0, 'deep': 3, 'wake': -1}
        sleep_stages = [labels_soxai['wake']] * len(self.sleep_features)
        sleep_memberships = []

        # (2) Evaluate each trip independently
        for trip in range(len(sleep_trip_end)):

            # Initialize sleep membership for current trip
            L = sleep_trip_start[trip + 1] - sleep_trip_start[trip]
            sleep_membership = np.zeros((3, L))
            sleep_membership = np.vstack((sleep_membership, np.ones((1, L))))

            start_idx = sleep_trip_start[trip]
            end_idx = sleep_trip_end[trip]
            trip_features = pd.DataFrame({'hr_mean': HRs[start_idx: end_idx + 1],
                                          'hrv_mean': HRvs[start_idx: end_idx + 1]})

            trip_length = len(trip_features)
            stages, trip_memberships = [], []

            # (A) Baseline removal in HR mean
            baseObj = BaselineRemoval(list(trip_features['hr_mean']))
            if not all(x == 0 for x in list(trip_features['hr_mean'])):
                trip_features['hr_mean'] = baseObj.ZhangFit()

            # (B) Evaluate each cycle of the trip
            # (i) First cycle (always start with light sleep)
            first_cycle = True
            last_REM_idx = 0
            last_REM, next_cycle, state = next_cycle_fn(last_REM_idx, 0, trip_length, sample_interval)
            cycle = trip_features.iloc[last_REM: next_cycle, :]

            # Case 1:
            # The first cycle is the only cycle in the trip and <= 30 minutes
            # For this case, we assume only light stage can be achieved.
            if 0 <= len(cycle) * sample_interval <= 30:
                label_light = labels_soxai['light']
                y = [label_light] * len(cycle)
                y_soxai = get_stages(label_light, 2, 3, y)

                # Maintain a consistent order in the membership matrix (light, deep, REM)
                membership = np.vstack((np.ones((1, len(y_soxai))), np.zeros((2, len(y_soxai)))))

            # Case 2:
            # The first cycle is the only cycle in the trip and >30 but <= 70
            # For this case, we assume only light and deep stage can be achieved
            elif 30 < len(cycle) * sample_interval < 70:
                y, membership = predict_y_last(cycle)
                label_light = y[0]
                label_deep = [xi for xi in list(range(2)) if xi != label_light][0]
                y_soxai = get_stages(label_light, 2, label_deep, y)

                # Maintain a consistent order in the membership matrix (light, deep, REM)
                membership = membership[np.array([label_light, label_deep])]
                membership = np.vstack((membership, np.zeros((1, len(y_soxai)))))

            # Case 3:
            # The first cycle is followed by at least one other cycle
            else:
                y, membership = predict_y(cycle)
                label_REM, label_light, label_deep = find_labels(y, cycle, first_cycle)

                # Maintain a consistent order in the membership matrix (light, deep, REM)
                membership = membership[np.array([label_light, label_deep, label_REM])]

                y, cnt = trim_fn(y, label_REM, state, sample_interval)

                # Ensure that the next cycle starts in a REM stage
                if state and y[-1] == label_REM:
                    del y[-1]

                y_soxai = get_stages(label_light, label_REM, label_deep, y)

            stages.append(y_soxai)
            trip_memberships = membership[:, :len(y_soxai)]

            # (ii) Following cycles (always start with REM sleep)
            first_cycle = False
            while state:  # 'state' is a flag to know when the trip is complete
                cnt = 1
                last_REM, next_cycle, state = next_cycle_fn(last_REM_idx, len(y), trip_length, sample_interval)

                while cnt:  # 'cnt' is a flag to know when the cycle is complete
                    cycle = trip_features.iloc[last_REM: next_cycle, :]
                    y, membership = predict_y(cycle)
                    label_REM, label_light, label_deep = find_labels(y, cycle, first_cycle)

                    # Maintain a consistent order in the membership matrix (light, deep, REM)
                    membership = membership[np.array([label_light, label_deep, label_REM])]

                    y, cnt = trim_fn(y, label_REM, state, sample_interval)
                    next_cycle += 1

                    if next_cycle == trip_length:
                        state = 0  # trip is complete
                    if 0 < trip_length - next_cycle < 30/sample_interval:  # if the last cycle <30 minutes, merge it with the current cycle
                        cnt = 1;
                        next_cycle = trip_length
                        state = 0

                # Ensure that the next cycle starts in a REM stage
                if state and y[-1] == label_REM:
                    del y[-1]

                y_soxai = get_stages(label_light, label_REM, label_deep, y)
                last_REM_idx = last_REM
                stages.append(y_soxai)
                trip_memberships = np.hstack((trip_memberships, membership[:, :len(y_soxai)]))

            trip_stages = [item for stage in stages for item in stage]
            sleep_stages[start_idx: start_idx + len(trip_stages)] = trip_stages

            trip_memberships = np.vstack((trip_memberships, np.zeros((1, trip_memberships.shape[1]))))

            # sleep_membership[:, start_idx: start_idx + len(trip_stages) ]  = trip_memberships
            sleep_membership[:, 0: len(trip_stages)] = trip_memberships
            sleep_memberships.append(sleep_membership)

        # (3) Correct deep staging using sigmoid function (Jiabin's suggestion)
        # (A) Only merge trips with < 30 minutes separation
        memberships_merged = [sleep_memberships[0]]
        trip_index_start = [0]
        for j in range(1, len(sleep_trip_start) - 1):
            if (sleep_trip_start[j] - sleep_trip_end[j - 1] - 1) * sample_interval > 30:
                memberships_merged.append(sleep_memberships[j])
                trip_index_start.append(sleep_trip_start[j])
            else:
                memberships_merged[-1] = np.hstack((memberships_merged[-1], sleep_memberships[j]))

        # (B) Tan function
        def y_normalize_fn(x0, sample_interval):
            max_sleep = int(8 * 60 / sample_interval)
            x = np.linspace(-10, 10, max_sleep)
            y = -np.arctan(x)
            a, b = 0, 1.2
            y_normalize = a + (y - np.min(y)) / (np.max(y) - np.min(y)) * (b - a)
            if x0 >= max_sleep:
                return a
            else:
                return y_normalize[x0]

        sleep_memberships = []
        for m in range(len(memberships_merged)):
            start_idx = trip_index_start[m]
            merge_membership = memberships_merged[m]
            y_fn = np.array([y_normalize_fn(x0, sample_interval) for x0 in list(range(0, merge_membership.shape[1]))])
            merge_membership[1, :] *= y_fn
            sleep_memberships.append(merge_membership)
        sleep_memberships = np.hstack(sleep_memberships)

        # (B) Correct the deep staging
        rows_membership = {0: 'light', 1: 'deep', 2: 'REM', 3: 'wake'}
        y_corrected = list(np.argmax(sleep_memberships, axis=0))
        sleep_stages_corrected = [labels_soxai[rows_membership[i]] for i in y_corrected]
        sleep_stages_corrected = assign_n1(sleep_stages_corrected)
        return sleep_stages_corrected

class LSTMSequenceTagger(nn.Module):
    
    def __init__(self, input_size, hidden_size, 
                         num_classes, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, 
                            hidden_size=hidden_size, 
                            batch_first=True,
                            bidirectional=True)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes) # hidden_size * 2 because of bidirectional

    def forward(self, x):
        out, _ = self.lstm(x)  # out shape: (batch, seq_len, hidden_size*2)
        out = self.dropout(out)
        logits = self.fc(out)  # logits shape: (batch, seq_len, num_classes)
        return logits
    
def run_LSTM(df_cluster: pd.DataFrame) -> list:
    '''
    Loads and runs the saved LSTM model for sleep staging.
    
    Args:
        df_cluster (pd.DataFrame): Dataframe with sleep cluster data.
        
    Returns:
        whole_night_stages(list) : List of sleep stages for the cluster.
    '''
    
    # (1) ML Feature Preprocessing
    # LSTM labels
    label_encoding = {0: 'deep', 
                      1:'light', 
                      2: 'rem', 
                      3: 'wake'}
    
    # SOXAI labels
    stages_soxai = {'wake': -1, 
                    'rem': 0, 
                    'light': 1,
                    'deep': 3}

    chosen_features = [ 'HRi', 'T',  'HRVi', 
                       'zcm', 'pim','time_s', 'linear',
                        'min_cos', 
                       'max_cos'] 
    
    # Rename columns for consistency
    df_eval = df_cluster.rename(columns = {'hr_mean': 'HRi',
                                        'hrv_mean': 'HRVi',
                                        'actigraph': 'zcm'
                                        })
    # Add time features
    df_eval = add_time_features(df_eval)

    # Replace NaN with 0
    df_eval[chosen_features] = df_eval[chosen_features].fillna(0)
    
    # Normalize time features
    time_features = ['time_s', 'min_cos', 'max_cos', 'linear']
    df_eval[time_features] = (df_eval[time_features] - df_eval[time_features].mean()) / df_eval[time_features].std()
    
    ring_features = ['HRi','zcm', 'pim', 'T', 'HRVi']
    df_eval[ring_features] = (df_eval[ring_features] - df_eval[ring_features].mean()) / df_eval[ring_features].std()
    
    # (2) Load model
    device = 'cpu'
    model = LSTMSequenceTagger(input_size=len(chosen_features),
                               hidden_size=256,
                               num_classes=4).to(device)
    
    weights_path = resources.files("SOXAI_SDK.util") / "1min_model_allfeatures.pth"
    model.load_state_dict(torch.load(weights_path, map_location=device))
    
    model.eval()  
    
    # Apply model
    X_test = df_eval[chosen_features].fillna(0).values.astype('float32')
    X_test = torch.tensor(X_test).unsqueeze(0).to(device)  
    
    with torch.no_grad():
        output = model(X_test)  
        y_pred = output.argmax(dim=2).cpu().numpy().flatten() 
        
    whole_night_stages = [stages_soxai[label_encoding[i]] for i in y_pred]
    whole_night_stages = assign_n1(whole_night_stages)
    
    return whole_night_stages

def correct_light_wake(whole_night_stages: np.ndarray, df_cluster: pd.DataFrame, sample_interval_RNN: int = 1) -> np.ndarray:
    '''
    Overwrites LSTM wake predictions with Yamamoto-sensei's model.
    Args:
        whole_night_stages (np.ndarray): The sleep staging from the LSTM model.
        df_cluster (pd.DataFrame): Dataframe containing Yamamoto-sensei's model for sleep/wake staging.
        sample_interval_RNN (int): The RNN time interval in minutes.
    Returns:
        whole_night_stages (np.ndarray): The corrected sleep staging.
    '''
    
    label_wake = -1
    label_light = 1
    
    sleep_column = "sleep_seq" if "sleep_seq" in df_cluster.columns else "sleep"
    wake_RNN = np.where(whole_night_stages == label_wake)
    wake_CK = np.where(np.array(df_cluster[sleep_column]) != sample_interval_RNN) [0]
    wake_idx = np.intersect1d(wake_RNN, wake_CK) # true wake
    
    whole_night_stages[wake_RNN] = label_light # light
    whole_night_stages[wake_idx] = label_wake # wake
    
    # No sleep staging for sleep sequences < 30 min:
    lim_light = 30
    sleep_seq = find_sleep_sequences(whole_night_stages, label_wake)
    sleep_seq = [list(range(i[0], i[1] + 1)) for i in sleep_seq if (i[1] - i[0])* sample_interval_RNN < lim_light]
    for seq in sleep_seq:
        whole_night_stages[seq] = label_light
        
    return whole_night_stages      

def find_sleep_sequences(whole_night_stages, label_wake):
    sleep_seq = []
    in_sequence = False
    start = 0

    for i, num in enumerate(whole_night_stages):
        if num != label_wake:
            if not in_sequence:
                start = i
                in_sequence = True
        else:
            if in_sequence:
                sleep_seq.append([start, i - 1])
                in_sequence = False

    if in_sequence:
        sleep_seq.append([start, len(whole_night_stages) - 1])

    return sleep_seq

def add_time_features(df_eval: pd.DataFrame) -> pd.DataFrame:
    '''
    Adds the time features for the LSTM model.
    
    Args:
        df_eval (pd.DataFrame): The dataframe for evaluation of the LSTM model.
    Returns:
        df_eval (pd.DataFrame): The dataframe for evaluation, with time features added.
    '''
    
    # (1) Seconds since sleep start
    time_seconds = [(df_eval['time'].iloc[i] - df_eval['time'].iloc[0]).total_seconds() for i in range(len(df_eval))]
    
    # (2) Linear time since 6 PM
    ts = df_eval['time'].iloc[0]
    today_6pm = ts.replace(hour=18, minute=0, second=0, microsecond=0)
    closest_earlier_6pm = today_6pm if ts >= today_6pm else today_6pm - pd.Timedelta(days=1)
    T = (df_eval['time'].iloc[1] - df_eval['time'].iloc[0]).total_seconds()
    delta_T = int(((df_eval['time'].iloc[-1] - closest_earlier_6pm).total_seconds() + 300)/T)
    time_6pm_seconds = [i*T for i in range(0, delta_T)] [-len(df_eval['time']):]   
    
    # (3) Cos functions for sleep cycle
    min_T = int(90 * 60) # seconds
    max_T = int(110 * 60) # seconds
    min_cos = [np.cos(2 * np.pi * t / min_T) for t in time_seconds]
    max_cos = [np.cos(2 * np.pi * t / max_T) for t in time_seconds]
    
    df_eval['time_s'] = time_seconds
    df_eval['linear'] = time_6pm_seconds
    df_eval['min_cos'] = min_cos
    df_eval['max_cos'] = max_cos
    
    return df_eval