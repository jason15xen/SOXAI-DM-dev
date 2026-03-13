import numpy as np
import math
from datetime import timedelta
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
import pandas as pd
import datetime
from .util.sleep_v00_00_01_20250403 import run_LSTM, correct_light_wake
from .preprocessing import recalculate_interval_time

class SleepModel(BaseEstimator, RegressorMixin):
    def __init__(self, sleep_latency, interval_time=5,
                 cluster_interval=3,
                 minimum_sleep_time=15,
                 user_sleep_window: dict = None):
        self.sleep_latency = sleep_latency
        self.interval_time = interval_time
        self.cluster_interval = cluster_interval
        self.minimum_sleep_time = minimum_sleep_time
        self.user_sleep_window = user_sleep_window
        self.daily_out = None
        self.detail_out = None

    def fit(self, features_input_dict, y=None):
        daily_detail_dict, daily_info = self.get_daily_and_detail(features_input_dict)
        self.detail_out = daily_detail_dict
        self.daily_out = daily_info
        
        return self

    def transform(self, features_input_dict, y=None):
        return [
             self.detail_out,
             self.daily_out 
        ]
    
    def group_sleep_clusters(self, sleep_stage_features_out: np.ndarray, sample_interval: int) -> list[list]:
        ''' 
        Groups sleep trips into the same cluster if wake < 3 hours.
        Args:
            sleep_stage_features_out (np.ndarray): sleep/wake array.
            sample_interval (int) : Sample interval in minutes between points.
        Returns:
            sleep_cluster (list): A list of sleep clusters with their start and end indices (inclusive)
        '''
        
        idx_sleep = np.where(sleep_stage_features_out == 10)[0]
        cluster_separation_limit = self.cluster_interval*60/sample_interval # 3 hours

        if len(idx_sleep):
            idx_separation = np.where(np.diff(idx_sleep) > cluster_separation_limit)[0]
            sleep_cluster = [[idx_sleep[0]]]
            for i in idx_separation:
                sleep_cluster[-1].append(idx_sleep[i])
                sleep_cluster.append([idx_sleep[i+1]])
            sleep_cluster[-1].append(idx_sleep[-1])
        else:
            sleep_cluster = []
            
        return sleep_cluster
    
    def resample_to_RNN_interval(self, features_input_df_original: pd.DataFrame, sample_interval_RNN = 1, max_sample_interval = 5) -> pd.DataFrame:
        '''
        Resamples the data to the desired sample interval.
        Useful in cases with a mix of sampling intervals for the same night and skips over missing data (no resampling)
        Args:
            features_input_dict_original (pd.DataFrames): The input features dict
            sample_interval_RNN (int): RNN's sampling interval in minutes.
            max_sample_interval (int): Missing data for more minutes than this interval will not be resampled.
                
        Returns:
            features_input_df_resampled (pd.DataFrame): A resampled dataframe.
        '''
        
        # (1) If applicable, find missing timestamps
        full_idx = pd.date_range(features_input_df_original["time"].min(), features_input_df_original["time"].max(), freq=f"{sample_interval_RNN}min")
        df_full = features_input_df_original.set_index("time").reindex(full_idx)
        df_full.index.name = "time"

        # (2) If applicable, only fill missing data <= 5min (change in sampling frequency)
        t_orig = features_input_df_original["time"].to_numpy()
        gaps_min = features_input_df_original["time"].diff().dt.total_seconds().to_numpy() / 60.0
        idx_full_pos = df_full.index.get_indexer(t_orig)

        allowed = np.zeros(len(df_full), dtype=bool)
        allowed[idx_full_pos] = True  # original rows are always "allowed"

        for i in range(1, len(t_orig)):
            if not np.isnan(gaps_min[i]) and gaps_min[i] <= max_sample_interval:
                start, end = idx_full_pos[i-1], idx_full_pos[i]
                allowed[start:end+1] = True  # allow ffill in this region
        
        # If trimmed by processing, restore missing times
        last_time = df_full.index.max()
        extra_intervals = len(df_full['zc_seq'].iloc[-1]) - 1
        interval = pd.Timedelta(minutes=sample_interval_RNN)
        extra_times = [last_time + interval * (i + 1) for i in range(extra_intervals)]
        extra_df = pd.DataFrame(index=extra_times, columns=df_full.columns)

        df_ffill = pd.concat([df_full, extra_df])
        
        # Case 1: Interpolated features
        interpolated_features = ['hr_mean', 'hr_max', 'hr_min', 'hrv_mean', 'hrv_max', 'hrv_min', 'spo2_mean', 'spo2_max', 'spo2_min', 'T', 'respirate_rate', 'lf_hf']
        for feat in interpolated_features:
            if feat in df_ffill.columns:
                zero_indices = (df_ffill[feat].copy().ffill()  == 0) 
                df_ffill[feat] = df_ffill[feat].replace(0, np.nan)
                df_ffill[feat] = df_ffill[feat].interpolate(method='linear')
                df_ffill[feat][zero_indices] = 0
                
        # Case 2: Forward fill features
        ff_fill_features = ['wear', 'valid', 'dc', 'act_mlc']
        for feat in ff_fill_features:
            if feat in df_ffill.columns:
                df_ffill[feat] = df_ffill[feat].ffill()
        
        # Case 3: Split features evenly across timestamps
        if 'zc_seq' in df_ffill.columns:
            df_ffill['actigraph'] = self.list_fill(df_ffill['zc_seq'])
            df_ffill['actigraph'] = self.fill_nan_blocks(df_ffill['actigraph'].to_numpy(dtype=float), self.even_split_fill).astype(int)
        elif 'actigraph' in df_ffill.columns:
            df_ffill['actigraph'] = self.fill_nan_blocks(df_ffill['actigraph'].to_numpy(dtype=float), self.even_split_fill).astype(int)

        # Case 4: Fill missing timestamps with 0
        if 'ahi' in df_ffill.columns:
            df_ffill['ahi'] = df_ffill['ahi'].fillna(0)
    
        # Case 5: Split sleep evenly across timestamps       
        if 'sleep' in df_ffill.columns:
            sleep_arr = df_ffill['sleep'].to_numpy(dtype='float')
            filled_sleep = self.fill_nan_blocks(sleep_arr, self.sleep_fill)
            filled_sleep = (np.where(np.isnan(filled_sleep), 0, filled_sleep)).astype(int)
            df_ffill['sleep'] = filled_sleep
        
        # Case 6: Split sleep seq evenly across timestamps
        if 'sleep_seq' in df_ffill.columns:
            sleep_bits = self.fill_nan_blocks(df_ffill['sleep_seq'].to_numpy(dtype=float), self.binary_seq_fill)
            df_ffill['sleep_seq'] = [int(sleep_bits[i]) if sleep_bits[i] in [0,1] else int(filled_sleep[i]) for i in range(len(sleep_bits)) ]
            
        # (4) Restore NaN for disallowed interpolated rows
        is_original = df_ffill.index.isin(t_orig)
        mask_disallowed = (~allowed) & (~is_original[:len(allowed)])
        df_ffill.iloc[:len(allowed)][mask_disallowed] = np.nan
            
        features_input_df_resampled = df_ffill.reset_index().rename(columns={"index": "time"})
        
        return features_input_df_resampled

    def fill_nan_blocks(self, values: np.ndarray, fill_func) -> np.ndarray:
        '''
        Fills sequences of NaN values in a 1D array using a custom filling strategy.

        This utility function iterates through a NumPy array, and whenever it finds a non-NaN value
        followed by one or more NaNs, it applies a predefined fill_func to generate values that 
        will replace the current value and subsequent NaNs. Used to abstract shared logic across
        different time-series filling patterns.

        Args:
            values (np.ndarray): 1D array with NaNs and numeric values.
            fill_func (Callable): A function of form (value: float, length: int) -> List[float],
                                  returning the list of values to fill a block of given length.

        Returns:
            np.ndarray: A new array with NaNs filled according to the `fill_func`.
        '''

        values = np.array(values, dtype='float')  # Ensure float (for NaN)
        result = np.copy(values)

        i = 0
        while i < len(result):
            val = result[i]
            if not np.isnan(val):
                j = i + 1
                while j < len(result) and np.isnan(result[j]):
                    j += 1
                block_len = j - i  
                if block_len > 1:
                    fill_vals = fill_func(val, block_len)
                    if len(fill_vals) != block_len:
                        raise ValueError(f"fill_func returned wrong length: {len(fill_vals)} vs expected {block_len}")
                    result[i:j] = fill_vals
                i = j
            else:
                i += 1
                
        return result

    def even_split_fill(self, value: float, length: int)-> list[int]:
        '''
        Splits a numeric value evenly across a block of given length.
        Useful for upsampling.

        Args:
            value (float): The total value to be split.
            length (int): Number of elements to split the value across.

        Returns:
            List[int]: A list of integers summing to `value`, evenly distributed across `length`.
        '''

        base = int(value) // length
        remainder = int(value) % length
        parts = [base] * length
        for i in range(remainder):
            parts[i] += 1
            
        return parts
    
    def binary_seq_fill(self, value: float, length: int) -> list[int]:
        '''
        Converts an integer value into a binary sequence of fixed length.

        Useful for decoding sleep_seq fields where each bit represents 1 minute of sleep (1) or wake (0).
        The binary representation is padded with zeros or truncated to fit the specified length.

        Args:
            value (float): Integer value to convert (e.g., 3 → 0b11).
            length (int): Desired length of the output binary list.

        Returns:
            List[int]: Binary list of 0s and 1s, least significant bit first.
        '''

        bits = [int(b) for b in reversed(bin(int(value))[2:])]
        if len(bits) < length:
            bits += [0] * (length - len(bits))
            
        return bits[:length]
    
    def sleep_fill(self, value: float, length: int) -> list[int]:
        '''
        Generates a sequence of 1s and 0s to fill a sleep block based on the total sleep duration.

        For a given value, returns a list with up to value number of 1s (representing sleep)
        followed by 0s, so the block size matches the expected length. Designed for filling NaN sequences
        in a 'sleep' column.

        Args:
            value (float): Total duration of sleep
            length (int): Length of the block to fill (including the current and following NaNs).

        Returns:
            List[int]: A list containing up to value 1s, followed by 0s if needed.
        '''

        count = int(value)
        fill = [1] * min(count, length) + [0] * max(0, length - count)
        
        return fill
    
    def list_fill(self, col: pd.Series) -> pd.Series:
        '''
        Forward-fill a pandas Series where each cell is a list.
        Empty cells (NaN) are filled with the last non-empty list.
        '''
        expanded, buffer = [], []
        
        for val in col:
            if isinstance(val, list) and val:  
                buffer = val.copy()  
            if buffer:
                expanded.append(buffer.pop(0))  
            else:
                expanded.append(None)  
        return pd.Series(expanded, index=col.index)
    
    def remove_min_sleep_seq(self, sleep_stage_features_out: np.ndarray, sample_interval_RNN: int = 1) -> np.ndarray:
        '''
        Removes sleep stages less than the minimum sleep time required (changing them to wake)
        to avoid 'false starts'.
        
        Args:
            sleep_stage_features_out (np.ndarray): Array of sleep/wake (-10 and 1s) based on sleep seq.
            
        Returns:
            wake_sleep_stages (np.ndarray): Modified array of sleep/wake stages.
        '''
        wake_sleep_stages = sleep_stage_features_out.copy()  
        N = self.minimum_sleep_time
        is_ten = (wake_sleep_stages == 10).astype(int)

        diff = np.diff(np.concatenate(([0], is_ten, [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        for start, end in zip(starts, ends):
            length = (end - start) * sample_interval_RNN
            if length < N:
                # replace too short sleep with wake
                wake_sleep_stages[start:end] = -1  

        return wake_sleep_stages

    def select_main_sleep_cluster(self, sleep_cluster_sorted: list, features_input_df: pd.DataFrame) -> list:
        """
        Re-order sleep clusters so that the cluster with maximum overlap with
        self.user_sleep_window is treated as main sleep. Clusters outside the
        window remain in the list and will be output as naps.

        If user_sleep_window is not set, the original order (longest first) is
        returned unchanged.

        Args:
            sleep_cluster_sorted: list of [start_idx, end_idx, sleep_time],
                                   already sorted by duration (longest first).
            features_input_df: DataFrame whose 'time' column provides the
                               timestamps corresponding to cluster indices.

        Returns:
            Re-ordered cluster list with the user-preferred cluster at index 0.
        """
        if not self.user_sleep_window:
            return sleep_cluster_sorted

        user_start = pd.to_datetime(self.user_sleep_window.get("sleep_start"))
        user_end = pd.to_datetime(self.user_sleep_window.get("sleep_end"))

        if user_start is None or user_end is None:
            return sleep_cluster_sorted

        # Make timezone-aware if the df timestamps have tz info
        df_tz = features_input_df['time'].iloc[0].tzinfo if len(features_input_df) > 0 else None
        if df_tz is not None and user_start.tzinfo is None:
            user_start = user_start.tz_localize(df_tz)
            user_end = user_end.tz_localize(df_tz)
        elif df_tz is None and user_start.tzinfo is not None:
            user_start = user_start.tz_localize(None)
            user_end = user_end.tz_localize(None)

        def overlap_minutes(cluster):
            c_start = features_input_df['time'].iloc[cluster[0]]
            c_end = features_input_df['time'].iloc[min(cluster[1], len(features_input_df) - 1)]
            overlap = (min(c_end, user_end) - max(c_start, user_start)).total_seconds() / 60
            return max(0, overlap)

        best_idx = max(range(len(sleep_cluster_sorted)), key=lambda i: overlap_minutes(sleep_cluster_sorted[i]))
        if best_idx == 0:
            return sleep_cluster_sorted

        reordered = [sleep_cluster_sorted[best_idx]] + \
                    [c for i, c in enumerate(sleep_cluster_sorted) if i != best_idx]
        return reordered
    
    def trim_sleep_stages_to_user_window(self, whole_night_stages: np.ndarray, df_cluster: pd.DataFrame, sleep_out_trip: list, start_cluster: int,  
                                         rerun_LSTM_after_trim: bool = False, snap_to_wake: bool = False, snap_to_wake_threshold_min: int = 90  ) -> tuple[np.ndarray, list]:
        '''
        Trims sleep stages to the user-specified sleep window by setting
        everything outside the window to wake (-1). 
        Optionally, trim points can be snapped to the nearest wake stage in
        whole_night_stages to avoid cutting in the middle of a sleep stage.

        Args:
            whole_night_stages (np.ndarray): Sleep stages output from run_LSTM.
            df_cluster (pd.DataFrame): The cluster DataFrame passed to run_LSTM.
            sleep_out_trip (list): The current [start_idx, end_idx, sleep_time] cluster.
            start_cluster (int): The offset of df_cluster within features_input_df.
            rerun_LSTM_after_trim (bool): If True, re-runs LSTM on the trimmed region.
            snap_to_wake (bool): If True, snaps trim points to the nearest wake stage.
            snap_to_wake_threshold_min (int): If snap_to_wake is False, rerun LSTM if
                trim removes more than this many continuous sleep minutes.
        Returns:
            whole_night_stages (np.ndarray): Updated sleep stages after trimming.
            sleep_out_trip (list): Updated cluster boundaries after trimming.
        '''
        
        if not self.user_sleep_window:
            return whole_night_stages, sleep_out_trip
        
        user_start = pd.to_datetime(self.user_sleep_window.get("sleep_start"))
        user_end = pd.to_datetime(self.user_sleep_window.get("sleep_end"))

        if user_start is None and user_end is None:
            return whole_night_stages, sleep_out_trip
        
        cluster_times = pd.to_datetime(df_cluster["time"])
        whole_night_stages = np.array(whole_night_stages)
        wake_indices = np.where(whole_night_stages == -1)[0]

        # Ensure same timezone
        df_tz = df_cluster["time"].dt.tz  # Get timezone from the cluster data
        if user_start is not None:
            user_start = user_start.tz_localize(df_tz) if user_start.tzinfo is None else user_start.tz_convert(df_tz)
        if user_end is not None:
            user_end = user_end.tz_localize(df_tz) if user_end.tzinfo is None else user_end.tz_convert(df_tz)

        # Find trim indices
        trim_start_idx = 0
        trim_end_idx = len(whole_night_stages)

        if snap_to_wake:
            # Snap to nearest wake stage to avoid cutting in the middle of a sleep stage
            if len(wake_indices) == 0:
                return whole_night_stages, sleep_out_trip

            if user_start is not None and user_start > cluster_times.iloc[0]:
                user_start_idx = int(np.argmax(cluster_times >= user_start))
                candidates = wake_indices[wake_indices >= user_start_idx]
                trim_start_idx = int(candidates[0]) if len(candidates) else len(whole_night_stages)

            if user_end is not None and user_end < cluster_times.iloc[-1]:
                user_end_idx = int(np.argmax(cluster_times > user_end)) - 1
                candidates = wake_indices[wake_indices <= user_end_idx]
                trim_end_idx = int(candidates[-1]) + 1 if len(candidates) else 0
                
        else:
            # Use user input directly as truth
            if user_start is not None and user_start > cluster_times.iloc[0]:
                trim_start_idx = int(np.argmax(cluster_times >= user_start))

            if user_end is not None and user_end < cluster_times.iloc[-1]:
                trim_end_idx = int(np.argmax(cluster_times > user_end))

            # Check if trim removes more than threshold of continuous sleep
            def max_continuous_sleep(stages, from_idx, to_idx):
                region = stages[from_idx:to_idx]
                max_run, current_run = 0, 0
                for s in region:
                    if s != -1:
                        current_run += 1
                        max_run = max(max_run, current_run)
                    else:
                        current_run = 0
                return max_run  # in minutes (assuming 1min intervals)

            if rerun_LSTM_after_trim:
                start_removed = max_continuous_sleep(whole_night_stages, 0, trim_start_idx)
                end_removed = max_continuous_sleep(whole_night_stages, trim_end_idx, len(whole_night_stages))

                if not (start_removed > snap_to_wake_threshold_min or end_removed > snap_to_wake_threshold_min):
                    rerun_LSTM_after_trim = False  # Threshold not exceeded, no need to rerun

        # Guard against trimming everything
        if trim_start_idx >= trim_end_idx:
            return whole_night_stages, sleep_out_trip
        
        # Apply trim
        whole_night_stages[:trim_start_idx] = -1
        whole_night_stages[trim_end_idx:] = -1

        if rerun_LSTM_after_trim:
            df_cluster_trimmed = df_cluster.iloc[trim_start_idx:trim_end_idx, :].reset_index(drop=True)
            whole_night_stages[trim_start_idx:trim_end_idx] = run_LSTM(df_cluster_trimmed)

        # Update sleep_out_trip boundaries
        non_wake_indices = np.where(whole_night_stages != -1)[0]
        if len(non_wake_indices):
            sleep_out_trip = [
                start_cluster + non_wake_indices[0],
                start_cluster + non_wake_indices[-1],
                sleep_out_trip[2]
            ]

        return whole_night_stages, sleep_out_trip

    def get_daily_and_detail(self, features_input_dict):
        """
        Formats Daily and Detail Data for nice output (same output of SleepTimeIntervalConverter)
        Args:
            features_input_dict: dict, the input features dict
        Returns:
            detail_out: Formatted detail output.
            daily_out: Formatted daily output.
        """
        
        result_dict = self.calc_daily_detail(features_input_dict)
        daily_out = self.calc_daily(result_dict)
        detail_out = result_dict["daily_detail"]
        
        return detail_out, daily_out
    
    def calc_daily_detail(self, features_input_dict):
        """
        Calculate the daily detail information from input data.
        Args:
            features_input_dict: dict, the input features dict
        Returns:
            result_dict: dict, the output daily detail information including these data below
                - daily_detail
                - sleep_cluster
                - latency
                - spo2_data_list
                - nap_total_time
                - max_ahi
        """
        result_dict = {}
        SPO2_features_output = []
        input_time = features_input_dict["time"]
        
        # Define defaults (in cases with no sleep data)
        ahi_max, latency = 0, 0 
        SPO2_features_output = []
        nap_data = []
        detail_out = {
                        "time": [],
                        "hr_mean": [],
                        "hrv_mean": [],
                        "respiration": [],
                        "ahi": [],
                        "sleep": [],
                        "sleep_1min": []
                    }
        detail_out_1min = {
                            "time": [],
                            "hr_mean": [],
                            "hrv_mean": [],
                            "respiration": [],
                            "ahi": [],
                            "sleep": [],
                            "sleep_time": []
                            }
        sleep_cluster_sorted = [[]] # Doesn't exist if no sleep
        
        # RNN parameters
        max_sample_interval = 5 # To identify missing data
        sample_interval_RNN = 1 # Window size used in RNN model
        
        # Resample dataframe to RNN interval
        features_input_df_original = pd.DataFrame(features_input_dict)
        features_input_df_original['spo2_mean'] = features_input_dict['spo2_mean']
        features_input_df =  self.resample_to_RNN_interval(features_input_df_original, sample_interval_RNN, max_sample_interval)
        
        # Features
        sleep_column = "sleep_seq" if "sleep_seq" in features_input_df.columns else "sleep"
        num_one_feature = len(features_input_df)
        valid = np.array([i if ~np.isnan(i) else -1 for i in features_input_df['valid'] ] )
        temperature_features = np.array(features_input_df['T'])
        sleep_time_features = np.array(features_input_df[sleep_column]) # storing how much time user in stable state in each
        
        # Check if sleep exists
        sleep_stage_features_out = np.array([-1] * num_one_feature)  # for output of the sleep prediction
        if num_one_feature > 1:
            
            sleep_time_features[temperature_features < 27] = 0 # Invalid
            mask_validity = (valid == 1) & (temperature_features > 27) & (sleep_time_features == sample_interval_RNN) 
            sleep_stage_features_out[mask_validity] = 10 # Valid
            
            # Only keep sleeps greater than minimum
            sleep_stage_features_out = self.remove_min_sleep_seq(sleep_stage_features_out, sample_interval_RNN)
        
        # If sleep exists
        if 10 in sleep_stage_features_out: 
            
            # Make sleep clusters
            sleep_cluster = self.group_sleep_clusters(sleep_stage_features_out, sample_interval_RNN)
            
            # Add sleep time per cluster
            for i in range(len(sleep_cluster)): 
                sleep_cluster[i].append(sample_interval_RNN*len(np.where(sleep_stage_features_out[sleep_cluster[i][0] : sleep_cluster[i][1] + 1] == 10)[0]))
            sleep_cluster_sorted = sorted(sleep_cluster, key=lambda x: x[1] - x[0], reverse=True)

            # Re-order clusters if user specified a preferred sleep window
            sleep_cluster_sorted = self.select_main_sleep_cluster(sleep_cluster_sorted, features_input_df)

            # Only use the longest sleep cluster for sleep staging
            sleep_out_trip = sleep_cluster_sorted[0]
            
            # Naps
            nap_start = 1 if sleep_out_trip[2] > 30 else 0
            df_sleep = features_input_df.copy()
            if len(sleep_cluster_sorted) > nap_start:
                nap_data = []  
                for j in range(nap_start, len(sleep_cluster_sorted)):
                    nap_trip = sleep_cluster_sorted[j]
                    nap_start_index = nap_trip[0]
                    nap_end_index = nap_trip[1]

                    # Nap start time
                    if 0 <= nap_start_index - 2 < len(df_sleep):
                        nap_start_time_trip = df_sleep['time'].iloc[nap_start_index] - pd.to_timedelta(sleep_time_features[nap_start_index - 2], 'min')
                    else:
                        nap_start_time_trip = df_sleep['time'].iloc[nap_start_index]

                    # Nap end time
                    if nap_end_index < len(df_sleep):
                        nap_end_time_trip = df_sleep['time'].iloc[nap_end_index] - pd.to_timedelta(5 - sleep_time_features[nap_end_index], 'min')
                    else:
                        nap_end_time_trip = df_sleep['time'].iloc[nap_end_index]

                    df_nap = df_sleep[(df_sleep['time'] >= nap_start_time_trip) & (df_sleep['time'] < nap_end_time_trip)]
                    nap_total_time = sum(df_nap[sleep_column])
                    nap_data.append( {"nap_time": nap_total_time,
                                       "nap_start_time": nap_start_time_trip.isoformat() if pd.notna(nap_start_time_trip) else None,
                                       "nap_end_time": nap_end_time_trip.isoformat() if pd.notna(nap_end_time_trip) else None})
                    
            # Only naps, no long sleep cluster exists
            if not nap_start: 
                if -1 in list(features_input_df['ahi']):
                    ahi_max = -1
                    
            # Long sleep cluster exists
            else:
                
                # (1) Sleep staging with ML model
                # Include 1 wake before and after for normalization
                start_cluster = max(sleep_out_trip[0] - 1, 0)
                end_cluster = min(sleep_out_trip[1] + 2, len(features_input_df))
                
                df_cluster = features_input_df.iloc[start_cluster: end_cluster, :].reset_index(drop = True)
                whole_night_stages = run_LSTM(df_cluster)
                
                # Trim if user specifies
                rerun_LSTM_after_trim = False  # Toggle for study
                whole_night_stages, sleep_out_trip = self.trim_sleep_stages_to_user_window(whole_night_stages, df_cluster, sleep_out_trip, start_cluster, rerun_LSTM_after_trim)
                
                # Overwrite to match Yamamoto-sensei's model (sleep/wake)
                # Comment out for using RNN only model.
                # whole_night_stages = correct_light_wake(np.array(whole_night_stages), df_cluster, sample_interval_RNN)
        
                sleep_stage_features_out[start_cluster: end_cluster] = whole_night_stages

                # (2) Format output
                latency_zc_th = 80 * sample_interval_RNN # 400 for 5 min
                latency_max_count = 60/sample_interval_RNN # 1 hour max
                
                df_output = features_input_df.copy()
                df_output['stages'] = sleep_stage_features_out

                # (A) Format end of sleep trip
                # Trim data until the end of sleep trip
                sleep_end = min(sleep_out_trip[1] + 1 + max_sample_interval, len(df_output))
                df_output = df_output.iloc[0:sleep_end, :]
                
                # For user plot: add wake if no wake data at end:
                if df_output['stages'].iloc[-1] != -1 :
                    add_df = df_output.iloc[-1:, :].reset_index(drop = True)
                    add_df['time'].iloc[0] += pd.to_timedelta(sample_interval_RNN, 'min')
                    add_df['stages'].iloc[0] = -1
                    add_df['sleep'].iloc[0] = 0
                    if 'sleep_seq' in add_df.columns:
                        add_df['sleep_seq'].iloc[0] = 0
                    add_df[['actigraph']].iloc[0] = latency_zc_th * 3
                    df_output = pd.concat([df_output, add_df], axis = 0).reset_index(drop = True)
                    
                # Trim wake if excess wake data at end (max 30 min)
                if len(df_output[df_output['stages'] != -1]): # There is sleep
                    last_sleep_idx = df_output[df_output['stages'] != -1].index[-1] # Last sleep
                    while len(df_output) - last_sleep_idx > (max_sample_interval+1)/sample_interval_RNN:
                        df_output = df_output.iloc[:-1, :] 
                        
                # (B) Format start of sleep trip
                # Trim data to match the start of sleep (keeping sleep onset latency)
                sleep_start = max(sleep_out_trip[0], 0)

                # Find latency (same logic as Jiabin's previous code)
                df_latency = df_output.iloc[max(0, int(sleep_start - latency_max_count)): sleep_start]
                df_latency['flag'] = (df_latency['actigraph'] <= latency_zc_th) | (df_latency['actigraph'].shift() <= latency_zc_th)
                df_latency = df_latency[(df_latency['valid'] > 0) & (df_latency['T'] >= 27) & (df_latency['flag'] == True)]

                cut_idx = 0
                invalid_idx = np.where(np.diff(df_latency.index) != 1)[0]
                if len(invalid_idx):
                    cut_idx = invalid_idx[-1] + 1
                df_latency = df_latency.loc[cut_idx: , :]
                
                if len(df_latency) == 0 :
                    latency = 0
                elif sleep_start -1 in df_latency.index: 
                    latency = sample_interval_RNN - df_latency[sleep_column].loc[sleep_start - 1] + (len(df_latency) -1) * sample_interval_RNN
                else:
                    latency = sample_interval_RNN - df_output[sleep_column].loc[sleep_start - 1] + (len(df_latency)) * sample_interval_RNN
                    
                latency = max(latency, 4) # For user plot, don't use 0
                
                # Round lights off for the user plot
                # Trim start according to latency
                lights_off = df_output['time'].iloc[sleep_start] - pd.to_timedelta(math.ceil(latency/sample_interval_RNN)*sample_interval_RNN, 'min')
                lights_off = lights_off.floor(f"{max_sample_interval}min")
                df_output = df_output[df_output['time'] >= lights_off].reset_index(drop = True)

                # For user plot: add wake if no wake data at start:
                if df_output['stages'].iloc[0] != -1:
                    add_df = df_output.iloc[:1, :].reset_index(drop = True)
                    add_df['time'].iloc[0] -= pd.to_timedelta(sample_interval_RNN, 'min')
                    add_df['stages'].iloc[0] = -1
                    add_df['sleep'].iloc[0] = 0
                    if 'sleep_seq' in add_df.columns:
                        add_df['sleep_seq'].iloc[0] = 0
                    add_df['actigraph'].iloc[0] = latency_zc_th * 3
                    df_output = pd.concat([add_df, df_output], axis = 0).reset_index(drop = True)

                # (C) Prepare output
                invalid_mask = np.array(df_output["valid"]) == 0
                df_output = df_output[["time", "hr_mean", "hrv_mean",
                                       "respirate_rate", "ahi",
                                       "stages", "sleep", "spo2_mean"]]
                df_output.loc[df_output['stages'] == -1, ['hr_mean', 'hrv_mean']] = np.nan # Do not output a HR or HRV in wake state
                df_output.columns = ["time", "hr_mean", "hrv_mean",
                                       "respiration", "ahi", "sleep", "sleep_time", "spo2_data_list"]
                cols_to_nan = df_output.columns.difference(['time'])
                df_output.loc[invalid_mask, cols_to_nan] = np.nan
                if -1 in list(df_output["ahi"]):
                    # contain invalid AHI (switch off) data during sleep
                    ahi_max = -1
                else:
                    df_sleep_only = df_output[df_output['sleep']!= -1].reset_index(drop = True)
                    total_sleep_time_exclude_awake = len(df_sleep_only) * sample_interval_RNN
                    ahi_ratio = np.nansum(df_sleep_only["ahi"]) * 10 / (total_sleep_time_exclude_awake * 60)
                    ahi_max = ratio_ahi_converter(ahi_ratio)
                
                df_output[['ahi', 'respiration', 'sleep', 'sleep_time']] = df_output[['ahi', 'respiration', 'sleep', 'sleep_time']].round().astype("Int64")
                daily_detail_dict = df_output.to_dict(orient='list')
                detail_out, detail_out_1min, SPO2_features_output = self.calc_daily_detail_TimeConverted(daily_detail_dict, input_time) # Added TimeConverter directly
                
        result_dict["daily_detail"] = detail_out
        result_dict["detail_out_1min"] = detail_out_1min
        result_dict["sleep_cluster"] = sleep_cluster_sorted
        result_dict["latency"] = latency
        result_dict["spo2_data_list"] = SPO2_features_output
        result_dict[ "nap_data"] = nap_data
        result_dict["max_ahi"] = ahi_max
        
        return result_dict

    def calc_daily(self, result_dict: dict) -> dict:
        """
        Previously SleepTimeIntervalConverter.calc_daily()
        
        Calculate the daily sleep summary information from the data calculated by calc_daily_detail.
        Args:
            result_dict: dict, the input features dict
        Returns:
            daily_out: dict, the output daily summary information
        """
        from .common import take_nonzero_nanmean_float, take_nonzero_nanmin, take_nonzero_nanmax
        # Define the calculation function
        take_nonzeronan_mean = lambda x: (
            0 if len(valid := np.array(x)[(np.array(x) != 0) & (~pd.isna(x))]) == 0 
            else int(np.mean(valid))
        )

        # Extract the features
        health_detail = result_dict.get("daily_detail")
        nap_data = result_dict.get("nap_data")
        
        # Default (for when there's no sleep data)
        daily_out = {
                        "sleep_start_time": None,
                        "sleep_start_time_include_latency": None,
                        "sleep_end_time": None,
                        "sleep_total_time": 0,
                        "sleep_total_time_include_latency": 0,
                        "sleep_rem_time": 0,
                        "sleep_n1_time": 0,
                        "sleep_n2_time": 0,
                        "sleep_n3_time": 0,
                        "sleep_light_time": 0, 
                        "sleep_deep_time": 0,
                        "sleep_score": 0,
                        "sleep_efficiency": 0,
                        "sleep_efficiency_include_latency": 0,
                        "sleep_nap_time": 0,
                        "sleep_nap_data": [],
                        "sleep_hr_mean": 0,
                        "sleep_hr_min": 0,
                        "sleep_hrv_mean": 0,
                        "sleep_respiration_rate": 0,
                        "sleep_ahi_max": 0,
                        "sleep_latency": 0,
                        "sleep_awake_time": 0,
                        "sleep_awake_time_include_latency": 0,
                        "sleep_spo2_mean": 0,
                        "sleep_spo2_min": 0,
                        "sleep_spo2_max": 0,
                        "sleep_total_time_exclude_awake": 0
                    }
                             
        # If sleep data exist
        if len(health_detail.get("time")) > 0:
            
            sleep_cluster = result_dict.get("sleep_cluster")
            latency = result_dict.get("latency")
            spo2_data_list = result_dict.get("spo2_data_list")
            
            # Update nap data (only when there's sleep data)
            daily_out["sleep_nap_data"] = nap_data
            daily_out["sleep_nap_time"] = sum([dic["nap_time"] for dic in nap_data]) 
            daily_out["sleep_ahi_max"] = result_dict.get("max_ahi")
            
            # Only output the longest sleep
            sleep_out_trip = sleep_cluster[0]
            
            # If the longest sleep time is more than 30 minutes, then it is classified as sleep (less is classified as a nap)
            if sleep_out_trip[2] > 30: 
                
                daily_out["sleep_latency"] = int(latency)
                
                # Health data
                daily_out["sleep_hr_mean"] = take_nonzeronan_mean(health_detail.get("hr_mean", []))
                daily_out["sleep_hr_min"] = take_nonzero_nanmin(health_detail.get("hr_mean", []))
                daily_out["sleep_hrv_mean"] = take_nonzeronan_mean(health_detail.get("hrv_mean", []))
                daily_out["sleep_respiration_rate"] = take_nonzero_nanmean_float(health_detail.get("respiration", []))
                daily_out["sleep_spo2_mean"] = take_nonzeronan_mean(spo2_data_list)
                daily_out["sleep_spo2_min"] = take_nonzero_nanmin(spo2_data_list)
                daily_out["sleep_spo2_max"] = take_nonzero_nanmax(spo2_data_list)
                
                # Sleep data
                sleep_detail = result_dict.get("detail_out_1min")
                daily_out_1min = get_sleep_daily_info_from_one_min_interval_data(sleep_detail)
                daily_out["sleep_start_time"] = daily_out_1min["start_time"]
                daily_out["sleep_end_time"] = daily_out_1min["end_time"]
                daily_out["sleep_total_time"] = daily_out_1min["total_sleep_time"]
                daily_out["sleep_total_time_exclude_awake"] = daily_out_1min["total_sleep_time"] - daily_out_1min["awake_time"]
                daily_out["sleep_awake_time"] = daily_out_1min["awake_time"]
                daily_out["sleep_rem_time"] = daily_out_1min["REM_time"]
                daily_out["sleep_n1_time"] = daily_out_1min["n1_time"]
                daily_out["sleep_n2_time"] = daily_out_1min["n2_time"]
                daily_out["sleep_n3_time"] = daily_out_1min["n3_time"]
                daily_out["sleep_light_time"] = daily_out_1min["n1_time"] + daily_out_1min["n2_time"]
                daily_out["sleep_deep_time"] = daily_out_1min["n3_time"]
                daily_out["sleep_efficiency"] = daily_out_1min["efficiency"]
                daily_out["sleep_score"] = daily_out_1min["sleep_score"]
                daily_out["sleep_start_time_include_latency"] = daily_out_1min["start_time"] - pd.to_timedelta(daily_out["sleep_latency"], 'minutes')
                daily_out["sleep_total_time_include_latency"] = daily_out_1min["total_sleep_time"] + daily_out["sleep_latency"]
                daily_out["sleep_awake_time_include_latency"] = daily_out_1min["awake_time"] + daily_out["sleep_latency"]
                daily_out["sleep_efficiency_include_latency"] = daily_out["sleep_total_time_exclude_awake"]/(daily_out_1min["total_sleep_time"] + daily_out["sleep_latency"])

        return daily_out
    
    def calc_daily_detail_TimeConverted(self, daily_detail_dict: dict, input_time: list) -> dict:
        """
        Previously SleepTimeIntervalConverter.calc_daily_detail()
        
        For the chosen interval, calculate the daily detail information from the input features.
        
        Args:
            daily_detail_dict: dict, the input features dict sampled at 1min
            input_time (list): List of original input timestamps.
        Returns:
            result_dict: dict, the output daily detail information including 1min interval sleep stage
        """
        
        # recalculate interval_time based on the input data (from Shibata-san)
        self.interval_time = recalculate_interval_time(
                                                        input_time, 
                                                        self.interval_time
                                                        )

        detail_out_1min = {k: v for k, v in daily_detail_dict.items() if k != 'spo2_data_list'} # The original daily_detail is sampled at 1 min
        
        # If no sleep data, add empty sleep_1min
        if len(daily_detail_dict["time"]) == 0:
            detail_out = {
                            "time": [],
                            "hr_mean": [],
                            "hrv_mean": [],
                            "respiration": [],
                            "ahi": [],
                            "sleep": [],
                            "sleep_1min": [],
                        }
            SPO2_features_output = []
            
        else:
            
            # The output of the RNN is 1min
            # Resampling to larger interval (e.g. 1min → 5min)
            sample_interval_RNN = 1
            sampling_interval = self.interval_time
            N = int(sampling_interval/sample_interval_RNN)
            
            # The final sampling should match the other models
            daily_detail_df = pd.DataFrame(daily_detail_dict)
            df_ds = daily_detail_df[daily_detail_df['time'].isin(input_time)].reset_index(drop = True)
            
            # If there is a wake, don't ignore it
            sleep_new = []
            for i in range(1, len(df_ds)):
                group = list(daily_detail_df[(daily_detail_df['time'] >= df_ds['time'].iloc[i-1]) & (daily_detail_df['time'] < df_ds['time'].iloc[i])]['sleep'])[:N]
                fill = -1
                if -1 in group:
                    df_ds['sleep'].iloc[i-1] = -1
                if np.isnan(group[-1]) :
                    fill = np.nan
                if len(group) < N:
                    group += [fill] * (N - len(group))    
                s = pd.Series(group).pipe(pd.to_numeric, errors="coerce")
                group = [None if pd.isna(x) else int(x) for x in s]
                sleep_new.append(group)
                
            # In case sleep is last group:
            start = df_ds['time'].iloc[-1]
            last_group = daily_detail_df.loc[daily_detail_df['time'] >= start, 'sleep'].tolist()[:N]
            fill = -1
            if -1 in last_group:
                df_ds.loc[len(df_ds)-1, 'sleep'] = -1
            if np.isnan(last_group[-1]):
                fill = np.nan
            if len(last_group) < N:
                last_group += [fill] * (N - len(last_group))
            s = pd.Series(last_group).pipe(pd.to_numeric, errors="coerce")
            last_group = [None if pd.isna(x) else int(x) for x in s]
            sleep_new.append(last_group)
            
            # HR and HRV filter
            k, window = 5, 15 
            min_hr, max_hr = 20, 150
            min_hrv, max_hrv = 10, 300
            df_ds['hr_mean'] = np.ceil(filter_mad(df_ds['hr_mean'], window, k, min_hr, max_hr))
            df_ds['hrv_mean'] = np.ceil(filter_mad(df_ds['hrv_mean'], window, k, min_hrv, max_hrv))
            
            df_ds[['ahi', 'respiration', 'sleep']] = df_ds[['ahi', 'respiration', 'sleep']].round().astype("Int64")
            df_ds[["ahi", "respiration", "sleep"]] = df_ds[["ahi", "respiration", "sleep"]].applymap(lambda x: None if pd.isna(x) else int(x))
            cols_NaN_None = [col for col in df_ds.columns if col != 'time']
            df_ds[cols_NaN_None] = df_ds[cols_NaN_None].replace({np.nan: None})
            
            detail_out_N = df_ds.to_dict(orient='list')
            detail_out = {
                            "time": detail_out_N["time"],
                            "hr_mean": detail_out_N["hr_mean"],
                            "hrv_mean": detail_out_N["hrv_mean"],
                            "respiration": detail_out_N["respiration"],
                            "ahi": detail_out_N["ahi"],
                            "sleep": detail_out_N["sleep"],
                            "sleep_1min": sleep_new,
                        }
            SPO2_features_output = detail_out_N['spo2_data_list']
        
        return detail_out, detail_out_1min, SPO2_features_output

def filter_mad(sequence, window=7, k=3, min_value=10, max_value=300):
    """
    Median Absolute Deviation (MAD) rolling window for outlier removal.
    
    Args:
        sequence (np.array): The original sequence.
        window (int): Window size in index.
        k (int): The deviation from the median allowed. Multiplied.
        min_value (int): The minimum value of the sequence.
        max_value (int): The maximum value of the sequence.

    Returns:
        filtered (np.array): The filtered sequence.
    """
 
    # Convert None to np.nan
    sequence = np.array(sequence, dtype=float)
    
    # Track original nan values
    original_nans = np.isnan(sequence)
    
    filtered = sequence.copy()
    half = window // 2
    
    # Identify outliers
    for i in range(len(sequence)):
        
        if original_nans[i]:
            continue
        
        if sequence[i] < min_value or sequence[i] > max_value:
            filtered[i] = np.nan
            continue
        
        start = max(0, i - half)
        end = min(len(sequence), i + half + 1)
        
        local_window = sequence[start:end]
        local_window = local_window[~np.isnan(local_window)]
        
        if len(local_window) == 0:
            continue
        
        local_median = np.median(local_window)
        mad = np.median(np.abs(local_window - local_median))
        
        if mad == 0:
            continue
        
        if abs(sequence[i] - local_median) > k * mad:
            filtered[i] = np.nan  
    
    # Interpolate outliers
    new_nans = np.isnan(filtered) & ~original_nans
    
    if np.any(new_nans):
        valid_mask = ~np.isnan(filtered)
        
        if np.sum(valid_mask) == 0:
            return filtered  # nothing to interpolate
    
        x = np.arange(len(filtered))
        
        filtered[new_nans] = np.interp(
            x[new_nans],
            x[valid_mask],
            filtered[valid_mask])
    
    # Restore original NaNs (non-outliers)
    filtered[original_nans] = np.nan
    
    return filtered

def choronotype_process(sleep_info_df):
    is_valid_sleep_data, sleep_info_df = extract_valid_sleep_total_time(sleep_info_df)
    if not is_valid_sleep_data:
        return None
    chronotype = classify_chronotype(sleep_info_df["sleep_start_time_offset_mins"].to_list())
    return chronotype

# determine whether sleep data is valid or not and delete invalid sleep start time.
def extract_valid_sleep_total_time(sleep_info_df):
    count = 0
    for index, row in sleep_info_df.iterrows():
        if row["sleep_total_time"] >= 180:
            count += 1
        else:
            sleep_info_df["sleep_start_time_offset_mins"][index] = np.nan
    if count >= 30:
        return True, sleep_info_df
    else:
        return False, sleep_info_df


def classify_chronotype(sleep_start_time_list):
    sigma_start_time = np.nanstd(sleep_start_time_list)
    median_start_time = np.nanmedian(sleep_start_time_list)
    # threshold determined by past data.
    if sigma_start_time > 240:
        return 'irregular'
    compare_time_base = -300 #datetime.time(19, 0, 0)
    compare_time_1 = -180 #datetime.time(21, 0, 0)
    compare_time_2 = -60 #datetime.time(23, 0, 0)
    compare_time_3 = 0 #datetime.time(0, 0, 0)
    compare_time_4 = 60 #datetime.time(1, 0, 0)
    compare_time_5 = 360 #datetime.time(6, 0, 0)
    if median_start_time >= compare_time_base and median_start_time <= compare_time_1:
        return 'early_morning'
    elif median_start_time > compare_time_1 and median_start_time <= compare_time_2:
        return 'morning'
    elif median_start_time > compare_time_2 and median_start_time <= compare_time_3:
        return 'intermediate'
    elif median_start_time > compare_time_3 and median_start_time <= compare_time_4:
        return 'night'
    elif median_start_time > compare_time_4 and median_start_time <= compare_time_5:
        return 'late_night'
    else:
        return "day_night_reverse"


def ratio_ahi_converter(ratio):
    if ratio < 0.010575:
        min_ratio = 0
        max_ratio = 0.010575
        min_ahi = 0
        max_ahi = 5
    elif ratio < 0.0198730:
        min_ratio = 0.010575
        max_ratio = 0.0198730
        min_ahi = 5
        max_ahi = 15
    elif ratio < 0.045527:
        min_ratio = 0.0198730
        max_ratio = 0.045527
        min_ahi = 15
        max_ahi = 30
    else:
        min_ratio = 0.045527
        max_ratio = 1
        min_ahi = 30
        max_ahi = 100
    ahi = (max_ahi - min_ahi) * (ratio - min_ratio) / (max_ratio - min_ratio) + min_ahi
    return int(ahi)

def get_sleep_daily_info_from_one_min_interval_data(detail_out_1min):
    """
    Calculate the daily summary information from the 1min interval sleep stage.
    Args:
        detail_out_1min (dict): All output sampled at 1min.
    Returns:
        daily_out_1min: dict, the output daily summary information
    """
    from .common import linear_score_model
    
    detail_out_df = pd.DataFrame(detail_out_1min)
    detail_out_sleep = detail_out_df[detail_out_df['sleep'] != -1]
    
    start_index_1min = detail_out_sleep.index[0]
    end_index_1min = detail_out_sleep.index[-1]
    start_time_1min = detail_out_sleep['time'].iloc[0]
    end_time_1min = detail_out_sleep['time'].iloc[-1] + pd.Timedelta(minutes=1)
    
    detail_out_trip = detail_out_df.iloc[start_index_1min: end_index_1min+1].reset_index(drop = True)
    
    total_time_1min = end_index_1min - start_index_1min + 1
    awake_time = len(detail_out_trip[detail_out_trip['sleep'] == -1])
    REM_time = len(detail_out_trip[detail_out_trip['sleep'] == 0])
    n1_time = len(detail_out_trip[detail_out_trip['sleep'] == 1])
    n2_time = len(detail_out_trip[detail_out_trip['sleep'] == 2])
    n3_time = len(detail_out_trip[detail_out_trip['sleep'] == 3])
    total_time_exclude_awake = total_time_1min - awake_time
    
    sleep_efficiency_1min = total_time_exclude_awake / total_time_1min
    sleep_recommendation = 480 # 8 hours sleep
    sleep_s_1min = round(100 * total_time_exclude_awake / total_time_1min) if total_time_1min / sleep_recommendation > 1 else round(100 * total_time_exclude_awake / sleep_recommendation)

    daily_out_1min = {
        "start_time": start_time_1min,
        "end_time": end_time_1min,
        "total_sleep_time": total_time_1min,
        "awake_time": awake_time,
        "REM_time": REM_time,
        "n1_time": n1_time,
        "n2_time": n2_time,
        "n3_time": n3_time,
        "efficiency": sleep_efficiency_1min,
        "sleep_score": linear_score_model(sleep_s_1min, (0, 0), (100, 100)),
    }

    return daily_out_1min