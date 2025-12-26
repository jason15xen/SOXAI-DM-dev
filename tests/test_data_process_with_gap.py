"""
Tests for data_process with data gaps.
データギャップがある場合の data_process のテスト

Regression test for 2025-12-08 production error:
When data has a 20-minute gap, empty strings were generated during 5-minute
resampling, causing TypeError: 'NoneType' object is not subscriptable.

2025-12-08 本番環境エラーの回帰テスト:
データに20分のギャップがある場合、5分リサンプリング時に空文字列が発生し
TypeError: 'NoneType' object is not subscriptable が発生する問題
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from datetime import timedelta

from SOXAI_SDK.common import data_process
from SOXAI_SDK.util.preprocess_to_5min import conbine_act_mlc_value, process_time


def create_test_data_with_gap():
    """
    Generate test data with a 20-minute gap.
    20分のギャップを含むテストデータを生成する

    Data structure / データ構造:
    - 03:34 ~ 03:53 (20 minutes of data / 20分間のデータ)
    - 03:54 ~ 04:12 (gap: no data / ギャップ: データなし)
    - 04:13 ~ 04:30 (18 minutes of data / 18分間のデータ)
    """
    base_time = pd.Timestamp('2025-12-08 03:34:00+00:00')

    times = []
    # 03:34 ~ 03:53 (20 minutes / 20分間)
    for i in range(20):
        times.append(base_time + timedelta(minutes=i))

    # 04:13 ~ 04:30 (18 minutes) - after 20-minute gap
    # 04:13 ~ 04:30 (18分間) - 20分のギャップ後
    gap_end_time = base_time + timedelta(minutes=39)  # 03:34 + 39 = 04:13
    for i in range(18):
        times.append(gap_end_time + timedelta(minutes=i))

    n = len(times)

    return {
        'time': times,
        'hr': [60] * n,
        'hrv': [30] * n,
        'r': [0.0] * n,
        'dc': [10000] * n,
        'zc': [10] * n,
        'steps': [0] * n,
        'actI': [0] * n,
        'T': [35.0] * n,
        'sleep_f': [1] * n,
        'wearing': [1] * n,
        'chg': [0] * n,
        'lf_hf': [2.0] * n,
        'act_mlc': [1] * n,
        'ahi': [0] * n,
        'respirate_rate': [15] * n,
        'ppg_config_0': [18] * n,
        'FW_version': [11038] * n,
        'sleep_seq': [0] * n,
    }


class TestDataProcessWithGap:
    """
    Tests for data_process with data gaps.
    データギャップがある場合の data_process テスト
    """

    def test_sleep_process_with_gap(self):
        """
        Verify sleep processing succeeds with data gaps.
        ギャップがあるデータで sleep 処理が成功することを確認
        """
        features = create_test_data_with_gap()

        result = data_process(
            features,
            'sleep',
            user_info=None,
            query_day='2025-12-08',
            interval_time=1
        )

        assert result is not None
        assert 'detail' in result
        assert 'daily_info' in result

    def test_health_process_with_gap(self):
        """
        Verify health processing succeeds with data gaps.
        ギャップがあるデータで health 処理が成功することを確認

        Regression test for 2025-12-08 production error:
        When interval_time=1, internal 5-minute resampling was executed,
        and empty strings in gap intervals caused TypeError.

        2025-12-08 本番環境エラーの回帰テスト:
        interval_time=1 の場合、内部で 5分リサンプリングが実行され、
        ギャップ区間で空文字列が発生して TypeError になる問題があった

        Fix / 修正箇所: SOXAI_SDK/util/preprocess_to_5min.py
        conbine_act_mlc_value now returns 0 instead of '' for empty lists.
        conbine_act_mlc_value 関数で空リストに対して '' ではなく 0 を返すように修正
        """
        features = create_test_data_with_gap()

        result = data_process(
            features,
            'health',
            interval_time=1
        )

        assert result is not None, "health processing should not return None"
        assert 'detail' in result, "result should contain 'detail' key"
        assert 'daily_info' in result, "result should contain 'daily_info' key"

    def test_activity_process_with_gap(self):
        """
        Verify activity processing succeeds with data gaps.
        ギャップがあるデータで activity 処理が成功することを確認
        """
        features = create_test_data_with_gap()

        result = data_process(
            features,
            'activity',
            user_info=None,
            is_activity_category=True,
            interval_time=1
        )

        assert result is not None, "activity processing should not return None"
        assert 'detail' in result
        assert 'daily_info' in result
        assert 'activity_category' in result


class TestProcessTimeResampling:
    """
    Tests for 5-minute resampling processing.
    5分リサンプリング処理のテスト
    """

    def test_conbine_act_mlc_value_empty_returns_zero(self):
        """
        Verify conbine_act_mlc_value returns 0 for empty list.
        conbine_act_mlc_value が空のリストに対して 0 を返すことを確認

        Regression test: Previously returned '' for empty list,
        which caused ValueError on subsequent int('') call.

        回帰テスト: 空のリストに対して '' を返していたため、
        後続の int('') で ValueError が発生していた
        """
        result = conbine_act_mlc_value([])
        assert result == 0, f"Expected 0 for empty list, got: {repr(result)}"

    def test_process_time_with_gap_no_empty_string(self):
        """
        Verify 5-minute resampling with data gaps does not produce empty strings.
        ギャップがあるデータの5分リサンプリングで空文字列が発生しないことを確認
        """
        features = create_test_data_with_gap()

        processed = process_time(features, interval_time=5)

        # Verify no empty strings in act_mlc
        # act_mlc に空文字列がないことを確認
        empty_count = sum(1 for x in processed['act_mlc'] if x == '')
        assert empty_count == 0, f"Found {empty_count} empty strings in act_mlc"
