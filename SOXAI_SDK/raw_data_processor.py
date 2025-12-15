"""生データを前処理し、data_processを実行するモジュール。
Module for preprocessing raw data and executing data_process.
"""
import datetime
from enum import Enum

import pandas as pd

from .common import (
    FIRESTORE_DB_FEATURES,
    FIRESTORE_PYTHON_FEATURES,
    INFLUX_DB_FEATURES,
    PYTHON_FEATURES,
    data_process,
    rename_df_column,
)


def _convert_to_local_time(time_str, time_zone_mins=540):
    """時刻文字列をローカル時刻文字列に変換する。
    Convert time string to local time string.

    Note:
        この関数はsoxai-api/time_utils.pyのconvert_to_local_timeと同じ挙動を持つ。
        TZ情報がない場合はUTCとして扱い、ターゲットTZに変換する。
        This function has the same behavior as convert_to_local_time in soxai-api/time_utils.py.
        If TZ info is missing, treat as UTC and convert to target TZ.

    Args:
        time_str: 時刻入力（str, pd.Timestamp, DatetimeIndex）/ Time input
        time_zone_mins: UTCからのオフセット（分）/ Offset from UTC in minutes (default: 540 for JST)

    Returns:
        str: ISO形式のローカル時刻文字列 / Local time string in ISO format
             変換できない場合はNone / None if conversion fails
    """
    try:
        tz_info = datetime.timezone(datetime.timedelta(minutes=time_zone_mins))

        # Handle different input types
        if isinstance(time_str, pd.DatetimeIndex):
            pd_time = time_str[0]
        elif hasattr(time_str, 'iloc') and len(time_str) > 0:
            pd_time = pd.Timestamp(time_str.iloc[0])
        else:
            pd_time = pd.Timestamp(time_str)

        if pd_time.tzinfo is None:
            pd_time = pd_time.tz_localize("UTC").tz_convert(tz_info)
        else:
            pd_time = pd_time.tz_convert(tz_info)
        return pd_time.isoformat()
    except Exception:
        return None


class DataSource(Enum):
    """データソースの種類を表すEnum。
    Enum representing the type of data source.
    """
    INFLUX_DB = "influx_db"
    FIRESTORE = "firestore"


# データソースごとのカラムマッピング定義
# Column mapping definitions for each data source
_COLUMN_MAPPINGS = {
    DataSource.INFLUX_DB: (INFLUX_DB_FEATURES, PYTHON_FEATURES),
    DataSource.FIRESTORE: (FIRESTORE_DB_FEATURES, FIRESTORE_PYTHON_FEATURES),
}


class RawDataProcessor:
    """生データのDataFrameを前処理し、data_processを実行するクラス。
    Class for preprocessing raw DataFrame and executing data_process.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        time_zone_mins: int = 540,
        data_source: DataSource = DataSource.INFLUX_DB,
    ):
        """初期化時にDataFrameの前処理を行う。
        Preprocess DataFrame during initialization.

        Args:
            df: 生データのDataFrame / Raw data DataFrame
            time_zone_mins: タイムゾーンオフセット（分）/ Timezone offset in minutes (default: 540 for JST)
            data_source: データソースの種類 / Type of data source (default: DataSource.INFLUX_DB)
        """
        self._time_zone_mins = time_zone_mins
        self._data_source = data_source
        self._interval_time = 1

        self._features = self._preprocess(df)

    def _preprocess(self, df: pd.DataFrame) -> dict:
        """DataFrameを前処理してdict形式に変換する。
        Preprocess DataFrame and convert to dict format.

        Args:
            df: 生データのDataFrame / Raw data DataFrame

        Returns:
            dict: 前処理済みのfeatures / Preprocessed features

        Raises:
            ValueError: 不明なデータソースが指定された場合 / When unknown data source is specified
        """
        if self._data_source not in _COLUMN_MAPPINGS:
            raise ValueError(f"Unknown data source: {self._data_source}")

        source_features, target_features = _COLUMN_MAPPINGS[self._data_source]
        working_df = rename_df_column(df, source_features, target_features)

        # タイムゾーン変換とソート
        # Timezone conversion and sorting
        working_df["time"] = working_df["time"].apply(
            _convert_to_local_time, time_zone_mins=self._time_zone_mins
        )
        working_df = working_df.sort_values(by="time").reset_index(drop=True)

        return working_df.to_dict("list")

    @property
    def interval_time(self) -> int:
        """interval_timeを取得する。
        Get the interval time.

        Returns:
            int: データ間隔（分）/ Data interval in minutes
        """
        return self._interval_time

    @property
    def features(self) -> dict:
        """前処理済みの特徴量データを取得する。
        Get the preprocessed features data.

        Returns:
            dict: 前処理済みの特徴量データ / Preprocessed features data
        """
        return self._features

    def set_interval_time(self, interval_time: int) -> 'RawDataProcessor':
        """interval_timeを設定する。
        Set the interval time.

        Args:
            interval_time: データ間隔（分）/ Data interval in minutes

        Returns:
            self: メソッドチェーン用 / For method chaining
        """
        self._interval_time = interval_time
        return self

    def process_sleep(self, user_info: dict = None, query_day: str = None) -> dict:
        """睡眠データを処理する。
        Process sleep data.

        Args:
            user_info: ユーザー情報（sleep_time_shift等を含む）/ User info including sleep_time_shift
            query_day: 処理対象の日付（'YYYY-MM-DD'形式）/ Target date in 'YYYY-MM-DD' format

        Returns:
            dict: {'detail': {...}, 'daily_info': {...}}
        """
        return data_process(
            self._features,
            "sleep",
            user_info=user_info,
            query_day=query_day,
            interval_time=self._interval_time
        )

    def process_health(self) -> dict:
        """健康データを処理する。
        Process health data.

        Returns:
            dict: {'detail': {...}, 'daily_info': {...}}
        """
        return data_process(
            self._features,
            "health",
            interval_time=self._interval_time
        )

    def process_activity(self, user_info: dict = None) -> dict:
        """活動データを処理する。
        Process activity data.

        Args:
            user_info: ユーザー情報（step_goal, weight等を含む）/ User info including step_goal, weight

        Returns:
            dict: {'detail': {...}, 'daily_info': {...}, 'activity_category': [...]}
        """
        return data_process(
            self._features,
            "activity",
            user_info=user_info,
            is_activity_category=True,
            interval_time=self._interval_time
        )

    def process_feature(self) -> dict:
        """特徴量データを処理する。
        Process feature data.

        Returns:
            dict: 処理結果 / Processing result
        """
        return data_process(
            self._features,
            "feature",
            interval_time=self._interval_time
        )
