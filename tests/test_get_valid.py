"""
get_valid関数のテスト
Tests for get_valid function

get_valid関数の動作を検証するテストを含みます。
Contains tests to verify the behavior of the get_valid function.
"""

import pytest
from datetime import datetime, timedelta
from SOXAI_SDK.preprocessing import get_valid


def create_test_data(num_points, interval_min=5, wear_pattern=None, chg_pattern=None, dc_pattern=None):
    """
    テストデータ生成ヘルパー関数
    Test data generation helper function

    Args:
        num_points: データポイント数 / Number of data points
        interval_min: 時間間隔（分） / Time interval in minutes
        wear_pattern: 装着状態パターン / Wearing status pattern
        chg_pattern: 充電状態パターン / Charging status pattern
        dc_pattern: DC値パターン / DC value pattern

    Returns:
        time, wear, chg, dc のタプル / Tuple of time, wear, chg, dc
    """
    start = datetime(2022, 10, 17, 0, 0)
    time = [start + timedelta(minutes=i * interval_min) for i in range(num_points)]
    wear = wear_pattern if wear_pattern is not None else [1] * num_points
    chg = chg_pattern if chg_pattern is not None else [0] * num_points
    dc = dc_pattern if dc_pattern is not None else [6000] * num_points
    return time, wear, chg, dc


class TestGetValid:
    """
    get_valid関数のテスト
    Tests for get_valid function

    get_valid関数は、装着状態・充電状態・DC値から有効データを判定します。
    valid_latencyで指定された時間(デフォルト30分)連続して有効条件を満たすと、
    遡ってバッファ内のすべてのポイントが有効になります。

    The get_valid function determines valid data based on wearing status, charging status, and DC value.
    When valid conditions are met continuously for the time specified by valid_latency (default 30min),
    all points in the buffer are retroactively marked as valid.
    """

    def test_valid_latency_accumulation(self):
        """
        valid_latency累積時間のテスト
        Test valid_latency accumulation

        充電なし連続30分で有効化し、遡って有効になることを確認
        Verify that 30 continuous minutes without charging enables validation retroactively
        """
        # テストデータ作成: 5分間隔で15ポイント、最初3ポイントは充電中
        # Create test data: 15 points at 5-min intervals, first 3 points charging
        chg_pattern = (
            [1, 1, 1] +  # Index 0-2: charging
            [0] * 12     # Index 3-14: not charging
        )
        time, wear, chg, dc = create_test_data(15, interval_min=5, chg_pattern=chg_pattern)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # インデックス0-2は充電中で無効
        # Index 0-2 are charging, therefore invalid
        assert result[0:3] == [0, 0, 0], (
            "First 3 points should be invalid (charging)"
        )

        # インデックス3以降は有効（30分累積達成後、遡って有効化）
        # Index 3 onward are valid (retroactively validated after 30min accumulation)
        assert result[3:] == [1] * 12, (
            "Points from index 3 should be valid after 30min accumulation"
        )

    def test_charging_invalidates_data(self):
        """
        充電中(chg=1)は無効
        Test that charging (chg=1) invalidates data

        すべて充電中の場合、すべてのポイントが無効
        When all points are charging, all points should be invalid
        """
        # テストデータ作成: すべて充電中
        # Create test data: all charging
        time, wear, chg, dc = create_test_data(10, chg_pattern=[1] * 10)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # すべてのポイントが無効
        # All points should be invalid
        assert result == [0] * 10, (
            "All points should be invalid when charging"
        )

    def test_not_wearing_invalidates_data(self):
        """
        装着なし(wearing=0)は無効
        Test that not wearing (wearing=0) invalidates data

        装着していない場合、すべてのポイントが無効
        When not wearing, all points should be invalid
        """
        # テストデータ作成: すべて未装着
        # Create test data: all not wearing
        time, wear, chg, dc = create_test_data(10, wear_pattern=[0] * 10)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # すべてのポイントが無効
        # All points should be invalid
        assert result == [0] * 10, (
            "All points should be invalid when not wearing"
        )

    def test_high_dc_invalidates_data(self):
        """
        dc >= 65000は無効
        Test that dc >= 65000 invalidates data

        DC値が65000以上の場合、該当ポイントは無効
        When DC value is >= 65000, those points should be invalid
        """
        # テストデータ作成: インデックス5でDC値が異常
        # Create test data: DC value abnormal at index 5
        dc_pattern = [6000] * 5 + [65000] + [6000] * 4
        time, wear, chg, dc = create_test_data(10, dc_pattern=dc_pattern)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # インデックス5で中断されるため、0-5は無効、6から再開で30分達成できない
        # Interrupted at index 5, so 0-5 are invalid, restart from 6 but can't reach 30min
        assert all(v == 0 for v in result), (
            "All points should be invalid due to DC interruption"
        )

    def test_interruption_resets_accumulation(self):
        """
        充電再開で累積時間リセット
        Test that charging interruption resets accumulation

        途中で充電すると累積時間がリセットされることを確認
        Verify that charging interruption resets accumulated time
        """
        # テストデータ作成: インデックス5で充電中断
        # Create test data: charging interruption at index 5
        chg_pattern = (
            [0, 0, 0, 0, 0] +  # Index 0-4: not charging
            [1] +               # Index 5: charging (interruption)
            [0] * 9             # Index 6-14: not charging
        )
        time, wear, chg, dc = create_test_data(15, chg_pattern=chg_pattern)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # 0-5は無効（充電中断により累積リセット）
        # 0-5 are invalid (accumulation reset by charging interruption)
        assert result[0:6] == [0, 0, 0, 0, 0, 0], (
            "Points 0-5 should be invalid due to interruption"
        )

        # 6以降は、インデックス12(6から30分後)で30分達成
        # 達成時に遡ってインデックス6-14がすべて有効化される
        # From index 6, 30min reached at index 12 (30min after index 6)
        # Upon reaching 30min, all indices 6-14 are retroactively validated
        assert result[6:] == [1] * 9, (
            "Points from 6 should all be valid (retroactively validated)"
        )

    def test_empty_or_single_point(self):
        """
        エッジケース: 空リスト、1ポイント、2ポイント
        Edge case: empty list, single point, two points

        累積時間が不足する場合の動作確認
        Verify behavior when accumulated time is insufficient
        """
        # 空リストの場合はIndexErrorが発生する（get_valid関数の実装上の制限）
        # Empty list causes IndexError (implementation limitation of get_valid function)
        with pytest.raises(IndexError, match="list index out of range"):
            get_valid([], [], [], [], 30)

        # 1ポイントのみの場合: len(wear) > 1の条件でループに入らない
        # Single point case: doesn't enter loop due to len(wear) > 1 condition
        start = datetime(2022, 10, 17, 0, 0)
        time = [start]
        wear = [1]
        chg = [0]
        dc = [6000]

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # 1ポイントではforループに入らず全て0
        # Single point doesn't enter the loop and remains 0
        assert result == [0], (
            "Single point should be invalid (doesn't enter loop)"
        )

        # 2ポイントの場合: 累積時間は5分のみで30分に到達しない
        # Two points case: accumulated time is only 5 minutes, doesn't reach 30min
        time_2pt = [start, start + timedelta(minutes=5)]
        wear_2pt = [1, 1]
        chg_2pt = [0, 0]
        dc_2pt = [6000, 6000]

        result_2pt = get_valid(time_2pt, wear_2pt, chg_2pt, dc_2pt, valid_latency=30)

        # 2ポイントでは累積5分のみ、30分未達で無効
        # Two points have only 5min accumulated, doesn't reach 30min threshold
        assert result_2pt == [0, 0], (
            "Two points should be invalid (only 5min accumulated)"
        )

    def test_two_points_with_short_latency(self):
        """
        2ポイントで短いvalid_latencyの場合
        Test two points with short valid_latency

        valid_latency=5なら2ポイント(5分間隔)で有効化される
        With valid_latency=5, two points (5min interval) should be validated
        """
        # 2ポイント、5分間隔、valid_latency=5分
        # Two points, 5-min interval, valid_latency=5min
        time, wear, chg, dc = create_test_data(2)

        result = get_valid(time, wear, chg, dc, valid_latency=5)

        # 累積5分でvalid_latency=5に到達、遡って全て有効
        # Accumulated 5min reaches valid_latency=5, all retroactively valid
        assert result == [1, 1], (
            "Two points should be valid when valid_latency=5"
        )

        # valid_latency=6なら無効のまま
        # With valid_latency=6, should remain invalid
        result_6min = get_valid(time, wear, chg, dc, valid_latency=6)

        # 累積5分ではvalid_latency=6に到達せず無効
        # Accumulated 5min doesn't reach valid_latency=6, remains invalid
        assert result_6min == [0, 0], (
            "Two points should be invalid when valid_latency=6"
        )

    @pytest.mark.parametrize("num_points,interval_min,valid_latency,expected_valid", [
        (7, 5, 30, True),   # 5分間隔7ポイント: 30分累積達成 / 7 points at 5-min: reaches 30min
        (6, 5, 30, False),  # 5分間隔6ポイント: 25分のみ（未達成） / 6 points at 5-min: only 25min
        (31, 1, 30, True),  # 1分間隔31ポイント: 30分累積達成 / 31 points at 1-min: reaches 30min
        (30, 1, 30, False), # 1分間隔30ポイント: 29分のみ（未達成） / 30 points at 1-min: only 29min
    ])
    def test_exact_latency_boundary(self, num_points, interval_min, valid_latency, expected_valid):
        """
        valid_latency境界値テスト
        Test valid_latency boundary value

        様々な間隔とポイント数での累積時間境界値を確認
        Verify boundary of accumulation time with various intervals and point counts
        """
        time, wear, chg, dc = create_test_data(num_points, interval_min=interval_min)

        result = get_valid(time, wear, chg, dc, valid_latency=valid_latency)

        if expected_valid:
            assert result == [1] * num_points, (
                f"{num_points} points at {interval_min}-min interval should be valid "
                f"when reaching {valid_latency}min"
            )
        else:
            assert result == [0] * num_points, (
                f"{num_points} points at {interval_min}-min interval should be invalid "
                f"when not reaching {valid_latency}min"
            )


    def test_1min_interval_with_interruption(self):
        """
        1分間隔データでの中断テスト
        Test interruption with 1-minute interval

        途中で充電すると累積がリセットされ、再度30分必要
        Charging interruption resets accumulation, requiring another 30min
        """
        # 50ポイント: インデックス15で充電中断、16から再開
        # 50 points: charging interruption at index 15, restart from 16
        chg_pattern = (
            [0] * 15 +  # Index 0-14: not charging
            [1] +       # Index 15: charging (interruption)
            [0] * 34    # Index 16-49: not charging
        )
        time, wear, chg, dc = create_test_data(50, interval_min=1, chg_pattern=chg_pattern)

        result = get_valid(time, wear, chg, dc, valid_latency=30)

        # 0-15は無効（充電中断で累積リセット）
        # 0-15 are invalid (accumulation reset by charging)
        assert result[0:16] == [0] * 16, (
            "Points 0-15 should be invalid due to interruption"
        )

        # 16から再開、インデックス46(16+30)で30分達成
        # Restart from 16, reaches 30min at index 46 (16+30)
        # インデックス16-49が有効化
        # Indices 16-49 are validated
        assert result[16:] == [1] * 34, (
            "Points from 16 should be valid after 30min accumulation"
        )


if __name__ == "__main__":
    # テストを実行
    # Run tests
    pytest.main([__file__, "-v"])
