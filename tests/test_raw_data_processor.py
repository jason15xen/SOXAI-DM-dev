"""Tests for RawDataProcessor / RawDataProcessorのテスト"""
import json
import os
from datetime import datetime, timedelta

import pandas as pd
import pytest

from SOXAI_SDK import RawDataProcessor, DataSource


# テストデータディレクトリ / Test data directory
TEST_DIR = os.path.dirname(__file__)


# =============================================================================
# Fixtures / フィクスチャ
# =============================================================================

@pytest.fixture
def sample_influx_df():
    """Sample InfluxDB format DataFrame / InfluxDB形式のサンプルDataFrame

    Note: _time format matches actual InfluxDB data (UTC with +00:00 suffix).
    _time形式は実際のInfluxDBデータ（UTC、+00:00サフィックス）と一致。
    """
    return pd.DataFrame({
        "_time": [
            "2024-01-01 00:00:00+00:00",
            "2024-01-01 00:01:00+00:00",
            "2024-01-01 00:02:00+00:00",
        ],
        "hr": [70, 72, 75],
        "hrv": [50, 52, 55],
        "r": [100, 101, 102],
        "dc": [10, 11, 12],
        "zc": [5, 6, 7],
        "steps": [100, 110, 120],
        "acti": [50, 51, 52],
        "temperature": [36.5, 36.6, 36.7],
        "sleep_f": [1, 1, 1],
        "wearing_f": [1, 1, 1],
        "chg": [0, 0, 0],
        "lf_hf": [1.5, 1.6, 1.7],
        "act_mlc": [2, 2, 2],
        "ahi": [0.5, 0.6, 0.7],
        "respirate_rate": [16, 16, 17],
        "ppg_config_0": [1, 1, 1],
        "sleep_seq": [0, 0, 0],
        "FW_version": [1000, 1000, 1000],
    })


@pytest.fixture
def sample_firestore_df():
    """Sample Firestore format DataFrame / Firestore形式のサンプルDataFrame"""
    return pd.DataFrame({
        "time": ["2024-01-01T00:00:00Z", "2024-01-01T00:01:00Z", "2024-01-01T00:02:00Z"],
        "hr": [70, 72, 75],
        "hrv": [50, 52, 55],
        "r": [100, 101, 102],
        "dc": [10, 11, 12],
        "zc": [5, 6, 7],
        "steps": [100, 110, 120],
        "acti": [50, 51, 52],
        "temperature": [36.5, 36.6, 36.7],
        "sleep_f": [1, 1, 1],
        "wearing_f": [1, 1, 1],
        "chg": [0, 0, 0],
    })


@pytest.fixture
def unsorted_influx_df():
    """Unsorted InfluxDB format DataFrame for sorting test / ソートテスト用の未ソートInfluxDB形式DataFrame

    Note: _time format matches actual InfluxDB data (UTC with +00:00 suffix).
    _time形式は実際のInfluxDBデータ（UTC、+00:00サフィックス）と一致。
    """
    return pd.DataFrame({
        "_time": [
            "2024-01-01 00:02:00+00:00",
            "2024-01-01 00:00:00+00:00",
            "2024-01-01 00:01:00+00:00",
        ],
        "hr": [75, 70, 72],
        "hrv": [55, 50, 52],
        "r": [102, 100, 101],
        "dc": [12, 10, 11],
        "zc": [7, 5, 6],
        "steps": [120, 100, 110],
        "acti": [52, 50, 51],
        "temperature": [36.7, 36.5, 36.6],
        "sleep_f": [1, 1, 1],
        "wearing_f": [1, 1, 1],
        "chg": [0, 0, 0],
        "lf_hf": [1.7, 1.5, 1.6],
        "act_mlc": [2, 2, 2],
        "ahi": [0.7, 0.5, 0.6],
        "respirate_rate": [17, 16, 16],
        "ppg_config_0": [1, 1, 1],
        "sleep_seq": [0, 0, 0],
        "FW_version": [1000, 1000, 1000],
    })


@pytest.fixture
def influx_df_without_timezone():
    """InfluxDB DataFrame without timezone info / timezone情報なしのInfluxDB形式DataFrame

    When _time has no timezone, it is treated as UTC and converted to JST.
    _timeにtimezoneがない場合、UTCとして扱われJSTに変換される。

    Note: This matches soxai-api/time_utils.py behavior.
    この動作はsoxai-api/time_utils.pyと同じ。
    """
    return pd.DataFrame({
        "_time": [
            "2024-01-01 00:00:00",  # Treated as UTC, converted to 09:00:00+09:00
            "2024-01-01 00:01:00",
            "2024-01-01 00:02:00",
        ],
        "hr": [70, 72, 75],
        "hrv": [50, 52, 55],
        "r": [100, 101, 102],
        "dc": [10, 11, 12],
        "zc": [5, 6, 7],
        "steps": [100, 110, 120],
        "acti": [50, 51, 52],
        "temperature": [36.5, 36.6, 36.7],
        "sleep_f": [1, 1, 1],
        "wearing_f": [1, 1, 1],
        "chg": [0, 0, 0],
        "lf_hf": [1.5, 1.6, 1.7],
        "act_mlc": [2, 2, 2],
        "ahi": [0.5, 0.6, 0.7],
        "respirate_rate": [16, 16, 17],
        "ppg_config_0": [1, 1, 1],
        "sleep_seq": [0, 0, 0],
        "FW_version": [1000, 1000, 1000],
    })


@pytest.fixture
def influx_df_from_json():
    """InfluxDB format DataFrame from JSON test data / JSONテストデータからInfluxDB形式のDataFrame

    Converts preprocessed test data (Python format) to InfluxDB format.
    前処理済みテストデータ（Python形式）をInfluxDB形式に変換。
    """
    json_path = os.path.join(TEST_DIR, "json/process/data_1min_interval.json")
    with open(json_path) as f:
        data = json.load(f)

    # Convert JST timestamps to UTC / JSTタイムスタンプをUTCに変換
    # e.g., "2022-10-17T00:00:00+09:00" -> "2022-10-16 15:00:00+00:00"
    utc_times = []
    for t in data["time"]:
        dt = datetime.fromisoformat(t.replace("+09:00", ""))
        dt_utc = dt - timedelta(hours=9)
        utc_times.append(dt_utc.strftime("%Y-%m-%d %H:%M:%S+00:00"))

    # Convert Python format to InfluxDB format / Python形式からInfluxDB形式へ変換
    influx_data = {
        "_time": utc_times,
        "hr": data["hr"],
        "hrv": data["hrv"],
        "r": data["r"],
        "dc": data["dc"],
        "zc": data["zc"],
        "steps": data["steps"],
        "acti": data["actI"],
        "temperature": data["T"],
        "sleep_f": data["sleep_f"],
        "wearing_f": data["wearing"],
        "chg": data["chg"],
        "lf_hf": data.get("lf_hf", [0] * len(data["time"])),
        "act_mlc": data.get("act_mlc", [0] * len(data["time"])),
        "ahi": data.get("ahi", [0] * len(data["time"])),
        "respirate_rate": data.get("respirate_rate", [0] * len(data["time"])),
        "ppg_config_0": data.get("ppg_config_0", [0] * len(data["time"])),
        "sleep_seq": [0] * len(data["time"]),
        "FW_version": [1000] * len(data["time"]),
    }
    return pd.DataFrame(influx_data)


# =============================================================================
# Unit Tests / ユニットテスト
# =============================================================================

class TestRawDataProcessorInit:
    """Tests for RawDataProcessor initialization / RawDataProcessor初期化のテスト"""

    def test_init_with_influx_db(self, sample_influx_df):
        """Test initialization with InfluxDB format / InfluxDB形式での初期化テスト"""
        processor = RawDataProcessor(
            sample_influx_df,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        assert processor._features is not None
        assert isinstance(processor._features, dict)

        # Check expected columns after preprocessing / 前処理後の期待されるカラム
        expected_columns = ["time", "hr", "hrv", "actI", "T", "wearing"]
        for col in expected_columns:
            assert col in processor._features, f"Column {col} not found in features"

    def test_init_with_firestore(self, sample_firestore_df):
        """Test initialization with Firestore format / Firestore形式での初期化テスト"""
        processor = RawDataProcessor(
            sample_firestore_df,
            time_zone_mins=540,
            data_source=DataSource.FIRESTORE
        )

        assert processor._features is not None
        assert isinstance(processor._features, dict)

    def test_default_interval_time(self, sample_influx_df):
        """Test default interval_time is 1 / デフォルトのinterval_timeが1であることをテスト"""
        processor = RawDataProcessor(sample_influx_df)

        assert processor._interval_time == 1


class TestRawDataProcessorSetIntervalTime:
    """Tests for set_interval_time method / set_interval_timeメソッドのテスト"""

    def test_set_interval_time(self, sample_influx_df):
        """Test set_interval_time updates value / set_interval_timeが値を更新することをテスト"""
        processor = RawDataProcessor(sample_influx_df)

        processor.set_interval_time(5)

        assert processor._interval_time == 5

    def test_method_chaining(self, sample_influx_df):
        """Test set_interval_time returns self / set_interval_timeがselfを返すことをテスト"""
        processor = RawDataProcessor(sample_influx_df)

        result = processor.set_interval_time(5)

        assert result is processor


class TestRawDataProcessorPreprocessing:
    """Tests for preprocessing logic / 前処理ロジックのテスト"""

    def test_time_sorting(self, unsorted_influx_df):
        """Test that data is sorted by time / データが時刻順にソートされることをテスト"""
        # Verify input is unsorted / 入力がソートされていないことを確認
        # Input order: [00:02, 00:00, 00:01] with hr=[75, 70, 72]
        assert unsorted_influx_df["hr"].tolist() == [75, 70, 72]

        processor = RawDataProcessor(
            unsorted_influx_df,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        # After sorting by time [00:00, 00:01, 00:02], hr should be [70, 72, 75]
        # ソート後、時刻順[00:00, 00:01, 00:02]に対応してhrは[70, 72, 75]
        assert processor._features["hr"] == [70, 72, 75]

        # Verify time is also sorted / 時刻もソートされていることを確認
        times = processor._features["time"]
        assert times == sorted(times)

    def test_timezone_conversion_from_utc(self, sample_influx_df):
        """Test timezone conversion from UTC to JST / UTCからJSTへのtimezone変換テスト

        When input has UTC timezone (+00:00), it is converted to JST (+09:00).
        入力がUTC(+00:00)の場合、JST(+09:00)に変換される。
        """
        processor = RawDataProcessor(
            sample_influx_df,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        times = processor._features["time"]
        # Input "00:00:00+00:00" (UTC) converts to "09:00:00+09:00" (JST)
        # 入力 "00:00:00+00:00" (UTC) は "09:00:00+09:00" (JST) に変換
        assert "+09:00" in times[0]
        assert "09:00:00" in times[0]

    def test_timezone_conversion_without_timezone(self, influx_df_without_timezone):
        """Test timezone handling when input has no timezone / 入力にtimezoneがない場合の処理テスト

        When input has no timezone, the time is treated as UTC and converted to JST.
        入力にtimezoneがない場合、UTCとして扱われJSTに変換される。

        Note: This matches soxai-api/time_utils.py behavior.
        この動作はsoxai-api/time_utils.pyと同じ。
        """
        processor = RawDataProcessor(
            influx_df_without_timezone,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        times = processor._features["time"]
        # Input "00:00:00" without TZ is treated as UTC -> converted to "09:00:00+09:00" (JST)
        # 入力 "00:00:00" (TZなし) は UTC として扱われ -> "09:00:00+09:00" (JST) に変換
        assert "+09:00" in times[0]
        assert "09:00:00" in times[0]  # UTC 00:00 -> JST 09:00


# =============================================================================
# End-to-End Tests / エンドツーエンドテスト
# =============================================================================

class TestRawDataProcessorEndToEnd:
    """End-to-end tests: DataFrame -> RawDataProcessor -> process_* / エンドツーエンドテスト

    Tests the full flow from DataFrame input through to data_process output.
    DataFrameの入力からdata_processの出力までの全フローをテスト。

    Note: These tests require full dependencies (torch, etc.) and may take longer to run.
    注意: これらのテストは完全な依存関係（torch等）が必要で、実行に時間がかかる場合があります。
    """

    def test_process_health(self, influx_df_from_json):
        """Test full flow for process_health / process_healthの全フローテスト"""
        processor = RawDataProcessor(
            influx_df_from_json,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        result = processor.process_health()

        assert isinstance(result, dict)
        assert "detail" in result
        assert "daily_info" in result

    def test_process_activity(self, influx_df_from_json):
        """Test full flow for process_activity / process_activityの全フローテスト"""
        processor = RawDataProcessor(
            influx_df_from_json,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )

        result = processor.process_activity()

        assert isinstance(result, dict)
        assert "detail" in result
        assert "daily_info" in result
        assert "activity_category" in result

    def test_process_health_with_interval_time(self, influx_df_from_json):
        """Test process_health with custom interval_time / カスタムinterval_timeでのprocess_healthテスト"""
        processor = RawDataProcessor(
            influx_df_from_json,
            time_zone_mins=540,
            data_source=DataSource.INFLUX_DB
        )
        processor.set_interval_time(5)

        result = processor.process_health()

        assert isinstance(result, dict)
        assert "detail" in result
        assert "daily_info" in result
