"""
Tests for FeaturesProcess._resolve_interval_time method.
FeaturesProcess._resolve_interval_time メソッドのテスト

Covers 8 patterns from GitHub Issue #233:
GitHub Issue #233 の8パターンをカバー:

| # | input data         | interval_time | expected |
|---|-------------------|---------------|----------|
| 1 | 5min (no gap)     | 5             | 5        |
| 2 | 5min (no gap)     | 1             | 5        |
| 3 | 5min (with gap)   | 5             | 5        |
| 4 | 5min (with gap)   | 1             | 5        |
| 5 | 1min (no gap)     | 5             | 5        |
| 6 | 1min (no gap)     | 1             | 1        |
| 7 | 1min (with gap)   | 5             | 5        |
| 8 | 1min (with gap)   | 1             | 1        |
"""

import json
import os

from SOXAI_SDK.preprocessing import FeaturesProcess

current_dir = os.path.dirname(__file__)
fixtures_dir = os.path.join(current_dir, '..', 'resources', 'fixtures')

with open(os.path.join(fixtures_dir, 'debug_config_1min_with_interpolate.json')) as f:
    fixture_1min = json.load(f)

with open(os.path.join(fixtures_dir, 'debug_config_5min_with_interpolate.json')) as f:
    fixture_5min = json.load(f)

time_data_1min = fixture_1min['ring_data_dict']['time']
time_data_5min = fixture_5min['ring_data_dict']['time']


def _remove_one_point(time_data):
    """
    Remove one data point at the middle to simulate a gap.
    中央の1点を削除して欠損をシミュレート
    """
    data = list(time_data)
    mid = len(data) // 2
    del data[mid]
    return data


def _remove_second_point(time_data):
    """
    Remove the second data point to simulate an early gap.
    2番目の要素を削除して先頭付近の欠損をシミュレート
    """
    data = list(time_data)
    del data[1]
    return data


class TestResolveIntervalTime:
    """
    Tests for FeaturesProcess._resolve_interval_time.
    FeaturesProcess._resolve_interval_time のテスト
    """

    def _resolve(self, time_data, interval_time):
        """Helper to call _resolve_interval_time via FeaturesProcess instance."""
        process = FeaturesProcess(interval_time=interval_time)
        return process._resolve_interval_time(time_data)

    def test_5min_no_gap_interval_5(self):
        """
        Pattern 1: 5min data (no gap), interval_time=5 -> 5
        パターン1: 5分データ (欠損なし), interval_time=5 -> 5
        """
        assert self._resolve(time_data_5min, 5) == 5

    def test_5min_no_gap_interval_1(self):
        """
        Pattern 2: 5min data (no gap), interval_time=1 -> 5
        パターン2: 5分データ (欠損なし), interval_time=1 -> 5
        """
        assert self._resolve(time_data_5min, 1) == 5

    def test_5min_with_gap_interval_5(self):
        """
        Pattern 3: 5min data (with gap), interval_time=5 -> 5
        パターン3: 5分データ (欠損あり), interval_time=5 -> 5
        """
        assert self._resolve(_remove_one_point(time_data_5min), 5) == 5

    def test_5min_with_gap_interval_1(self):
        """
        Pattern 4: 5min data (with gap), interval_time=1 -> 5
        パターン4: 5分データ (欠損あり), interval_time=1 -> 5
        """
        assert self._resolve(_remove_one_point(time_data_5min), 1) == 5

    def test_1min_no_gap_interval_5(self):
        """
        Pattern 5: 1min data (no gap), interval_time=5 -> 5
        パターン5: 1分データ (欠損なし), interval_time=5 -> 5
        """
        assert self._resolve(time_data_1min, 5) == 5

    def test_1min_no_gap_interval_1(self):
        """
        Pattern 6: 1min data (no gap), interval_time=1 -> 1
        パターン6: 1分データ (欠損なし), interval_time=1 -> 1
        """
        assert self._resolve(time_data_1min, 1) == 1

    def test_1min_with_gap_interval_5(self):
        """
        Pattern 7: 1min data (with gap), interval_time=5 -> 5
        パターン7: 1分データ (欠損あり), interval_time=5 -> 5
        """
        assert self._resolve(_remove_one_point(time_data_1min), 5) == 5

    def test_1min_with_gap_interval_1(self):
        """
        Pattern 8: 1min data (with gap), interval_time=1 -> 1
        パターン8: 1分データ (欠損あり), interval_time=1 -> 1
        """
        assert self._resolve(_remove_one_point(time_data_1min), 1) == 1

    def test_1min_second_point_removed_interval_1(self):
        """
        Pattern 8 variant: 1min data with 2nd point removed, interval_time=1 -> 1
        パターン8変形: 1分データの2番目を削除, interval_time=1 -> 1
        diff() produces [NaN, 2.0, 1.0, 1.0, ...] but mode() still returns 1.0
        """
        assert self._resolve(_remove_second_point(time_data_1min), 1) == 1

    def test_5min_second_point_removed_interval_5(self):
        """
        Pattern 3 variant: 5min data with 2nd point removed, interval_time=5 -> 5
        パターン3変形: 5分データの2番目を削除, interval_time=5 -> 5
        """
        assert self._resolve(_remove_second_point(time_data_5min), 5) == 5
