"""
FeaturesProcessクラスのテストコード
Test code for FeaturesProcess class

このファイルはSOXAI_SDK/preprocessing.py::FeaturesProcessクラスの動作を検証します。
This file validates the behavior of the FeaturesProcess class in SOXAI_SDK/preprocessing.py.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import json
import os
import pandas as pd
from unittest.mock import patch, MagicMock
from SOXAI_SDK.preprocessing import FeaturesProcess


# テストデータの読み込み用ヘルパー関数
# Helper function to load test data
def load_test_data(filename):
    """
    JSONテストデータを読み込む
    Load JSON test data

    Args:
        filename: テストデータファイル名 / Test data filename

    Returns:
        dict: テストデータ / Test data

    Raises:
        FileNotFoundError: テストデータファイルが見つからない場合 / If test data file is not found
    """
    current_dir = os.path.dirname(__file__)
    filepath = os.path.join(current_dir, 'json', 'process', filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Test data file not found: {filepath}")
    with open(filepath, 'r') as f:
        return json.load(f)


class TestFeaturesProcessBackwardCompatibility:
    """
    後方互換性テスト
    Backward compatibility tests

    preprocessing_bk.py::FeaturesProcessとpreprocessing.py::FeaturesProcessが
    同じ設定で同じ出力を生成することを検証します。

    Verifies that preprocessing_bk.py::FeaturesProcess and preprocessing.py::FeaturesProcess
    produce the same output with the same configuration.
    """

    @pytest.mark.parametrize("data_file, legacy_FeaturesProcess_result_file", [
        ("data_1.json", "legacy_result_data_1.json"),  # 全データが充電中 / All data charging
        ("data_2.json", "legacy_result_data_2.json"),  # 有効データが30分未満 / Valid data less than 30 minutes
        ("data_3.json", "legacy_result_data_3.json"),  # 有効データが30分以上 / Valid data more than 30 minutes
        ("data_4.json", "legacy_result_data_4.json"),  # 有効データが30分以上 / Valid data more than 30 minutes
    ])
    def test_same_output_as_legacy(self, data_file, legacy_FeaturesProcess_result_file):
        
        """
        旧バージョンと新バージョンで同じ出力が得られることを確認
        Verify that the new version produces the same output as the legacy version

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)
        # レガシー結果データを読み込む
        # Load legacy result data
        result_legacy = load_test_data(legacy_FeaturesProcess_result_file)

        # 新バージョン（同等のパラメータ）
        # New version (equivalent parameters)
        processor_new = FeaturesProcess()
        result_new = processor_new.fit_transform(test_data)

        legacy_keys = set(result_legacy.keys())
        new_keys = set(result_new.keys())
        new_keys.remove("pim")

        # すべてのキーが一致することを確認
        # Verify all keys match
        assert legacy_keys == new_keys, \
            f"Keys mismatch: legacy={legacy_keys}, new={new_keys}"

        # 各キーの値が一致することを確認
        # Verify values for each key match
        for key in result_legacy.keys():
            legacy_val = result_legacy[key]
            new_val = result_new[key]

            # timeキーの場合は特別処理（pd.Timestampオブジェクトまたは文字列のため）
            # Special handling for time key (because it's pd.Timestamp objects or strings)
            if key == 'time':
                assert len(legacy_val) == len(new_val), \
                    f"Time length mismatch: legacy={len(legacy_val)}, new={len(new_val)}"
                for i, (t_legacy, t_new) in enumerate(zip(legacy_val, new_val)):
                    assert pd.Timestamp(t_legacy) == pd.Timestamp(t_new), \
                        f"Time mismatch at index {i}: legacy={t_legacy}, new={t_new}"

            # act_mlcキーの場合はリストのリスト
            # act_mlc key is a list of lists
            elif key == 'act_mlc':
                assert len(legacy_val) == len(new_val), \
                    f"act_mlc length mismatch: legacy={len(legacy_val)}, new={len(new_val)}"
                for i, (mlc_legacy, mlc_new) in enumerate(zip(legacy_val, new_val)):
                    assert mlc_legacy == mlc_new, \
                        f"act_mlc mismatch at index {i}: legacy={mlc_legacy}, new={mlc_new}"

            # 数値リストの場合
            # For numeric lists
            else:
                assert len(legacy_val) == len(new_val), \
                    f"{key} length mismatch: legacy={len(legacy_val)}, new={len(new_val)}"

                # 各要素を比較
                # Compare each element
                for i, (v_legacy, v_new) in enumerate(zip(legacy_val, new_val)):
                    if key not in ["spo2_mean", "spo2_max", "spo2_min"]:
                        assert v_legacy == v_new, \
                            f"{key}[{i}] mismatch: legacy={v_legacy}, new={v_new}"


class TestFeaturesProcessOutputKeys:
    """
    出力キー検証テスト
    Output key validation tests

    FeaturesProcessの出力に必要なキーが含まれていることを検証します。
    Verifies that the FeaturesProcess output contains the required keys.
    """

    # 必須キー一覧
    # Required keys
    REQUIRED_KEYS = [
        'time',
        'hr_mean', 'hr_max', 'hr_min',
        'hrv_mean', 'hrv_max', 'hrv_min',
        'spo2_mean', 'spo2_max', 'spo2_min',
        'actigraph', 'sleep', 'calorie', 'steps',
        'T', 'wear', 'valid', 'dc',
        'act_mlc', 'ahi', 'respirate_rate'
    ]

    # オプショナルキー
    # Optional keys
    OPTIONAL_KEYS = ['lf_hf']

    @pytest.mark.parametrize("data_file", [
        "data_1.json",
    ])
    def test_required_keys_present(self, data_file):
        """
        必須キーが出力に含まれることを確認
        Verify that required keys are present in the output
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # 必須キーがすべて存在することを確認
        # Verify all required keys are present
        for key in self.REQUIRED_KEYS:
            assert key in result, f"Required key '{key}' is missing from output"

    @pytest.mark.parametrize("data_file", [
        "data_1.json",
    ])
    def test_optional_keys_when_present_in_input(self, data_file):
        """
        入力データにlf_hfがある場合、出力にも含まれることを確認
        Verify that lf_hf is included in output when present in input
        """
        # lf_hfを含むテストデータ
        # Test data with lf_hf
        test_data = load_test_data(data_file)

        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # lf_hfが出力に含まれることを確認
        # Verify lf_hf is in the output
        assert 'lf_hf' in result, "lf_hf should be in output when present in input"

    @pytest.mark.parametrize("data_file", [
        "data_1.json",
    ])
    def test_output_key_count(self, data_file):
        """
        出力キー数が期待値と一致することを確認
        Verify that the number of output keys matches expectations
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # 期待されるキー数を計算（lf_hfが入力に含まれる場合は+1）
        # Calculate expected key count (+1 if lf_hf is in input)
        expected_count = len(self.REQUIRED_KEYS)
        if 'lf_hf' in test_data:
            expected_count += 1

        result_keys = list(result.keys())
        result_keys.remove("pim")

        # キー数が期待値と一致することを確認
        # Verify key count matches expectation
        assert len(result_keys) == expected_count, \
            f"Expected {expected_count} keys, got {len(result_keys)}: {result_keys}"


class TestFeaturesProcessParameters:
    """
    パラメータ別動作確認テスト
    Parameter-specific behavior tests

    異なるパラメータ設定でFeaturesProcessが正しく動作することを検証します。
    Verifies that FeaturesProcess works correctly with different parameter settings.
    """

    @pytest.mark.parametrize("data_file, interval_time", [
        ("data_1.json", 1),
        ("data_1.json", 5),
    ])
    def test_interval_time_parameter(self, data_file, interval_time):
        """
        interval_timeパラメータが正しく機能することを確認
        Verify that the interval_time parameter works correctly

        Args:
            data_file: テストデータファイル名 / Test data filename
            interval_time: インターバル時間（分） / Interval time in minutes
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # 指定されたinterval_timeでFeaturesProcessを実行
        # Execute FeaturesProcess with specified interval_time
        processor = FeaturesProcess(interval_time=interval_time)
        result = processor.fit_transform(test_data)

        # act_mlcの各要素の長さがinterval_timeと一致することを確認
        # Verify that each element in act_mlc has length equal to interval_time
        for i, mlc in enumerate(result['act_mlc']):
            if mlc != ['00'] * interval_time and mlc != 0:  # validでない場合は['00', '00', ...]または0
                assert len(mlc) == interval_time, \
                    f"act_mlc[{i}] length should be {interval_time}, got {len(mlc)}: {mlc}"

    @pytest.mark.parametrize("data_file, is_interpolate, expected_invalid_points", [
        ("data_interpolate_test.json", True, 3),   # 最初の3ポイント(0-2)が充電中 / First 3 points (0-2) are charging
        ("data_interpolate_test.json", False, 3),  # 最初の3ポイント(0-2)が充電中 / First 3 points (0-2) are charging
    ])
    def test_interpolate_parameter(self, data_file, is_interpolate, expected_invalid_points):
        """
        is_interpolateパラメータが正しく機能することを確認
        Verify that the is_interpolate parameter works correctly

        補間の特性と動作 / Interpolation characteristics and behavior:

        smooth関数の処理フロー:
        1. 補間処理（is_interpolateがTrueの場合のみ）
        2. window_time分のウィンドウを移動させながら、ウィンドウ内の最初の有効値を取得
        3. 出力はウィンドウ内の最初の有効値（window_data[0]）

        Processing flow of smooth function:
        1. Interpolation (only when is_interpolate is True)
        2. Move window by window_time and get first valid value in window
        3. Output is first valid value in window (window_data[0])

        【補間あり (is_interpolate=True)】
        ステップ1: 欠損値（0）を前後の有効値から線形補間で埋める
        ステップ2: 10分間のウィンドウを1ポイントずつスライドさせ、ウィンドウ内の最初の有効値を取得

        補間により0が埋められるため、ウィンドウ内に含まれる値が細かく変化し、
        結果的に比較的滑らかな階段状パターンになります。

        例 / Example (5分間隔、window_time=10分):
        時刻:            0:00  0:05  0:10  0:15  0:20  0:25  0:30
        元データ:         65    70     0     0    75    80    85

        【ステップ1: 補間処理】
        補間後:           65    70    72    73    75    80    85  ← 0→72, 0→73に線形補間

        【ステップ2: ウィンドウ処理（各位置から10分間のウィンドウ）】
        i=0(0:00): 初期値 → 65
        i=1(0:05): window=[70,72]     (0:05-0:15の10分間) → 最初の値=70
        i=2(0:10): window=[72,73]     (0:10-0:20の10分間) → 最初の値=72
        i=3(0:15): window=[73,75]     (0:15-0:25の10分間) → 最初の値=73
        i=4(0:20): window=[75,80]     (0:20-0:30の10分間) → 最初の値=75
        i=5(0:25): window=[80,85]     (0:25-0:35の10分間) → 最初の値=80
        i=6(0:30): window=[85]        (0:30-0:40の10分間) → 最初の値=85

        最終出力:        [65, 70, 72, 73, 75, 80, 85]
        → 補間で埋まった値により、ウィンドウごとに異なる値が取得される
        → 比較的滑らかな変化（連続値の差が小さい: max_diff < 10.0程度）

        [With interpolation (is_interpolate=True)]
        Step 1: Fill missing values (0) by linear interpolation from surrounding values
        Step 2: Slide 10-minute window one point at a time, get first valid value in window

        Since interpolation fills zeros, values in window change finely,
        resulting in a relatively smooth step-like pattern.

        Example (5-min interval, window_time=10min):
        Time:            0:00  0:05  0:10  0:15  0:20  0:25  0:30
        Original:         65    70     0     0    75    80    85

        [Step 1: Interpolation]
        After interp:     65    70    72    73    75    80    85  ← 0→72, 0→73 by linear interp

        [Step 2: Window processing (10-min window from each position)]
        i=0(0:00): initial → 65
        i=1(0:05): window=[70,72]     (10min 0:05-0:15) → first value=70
        i=2(0:10): window=[72,73]     (10min 0:10-0:20) → first value=72
        i=3(0:15): window=[73,75]     (10min 0:15-0:25) → first value=73
        i=4(0:20): window=[75,80]     (10min 0:20-0:30) → first value=75
        i=5(0:25): window=[80,85]     (10min 0:25-0:35) → first value=80
        i=6(0:30): window=[85]        (10min 0:30-0:40) → first value=85

        Final output:    [65, 70, 72, 73, 75, 80, 85]
        → Interpolated values allow different values per window
        → Relatively smooth changes (small diffs: max_diff < ~10.0)

        【補間なし (is_interpolate=False)】
        ステップ1: 補間処理を行わない（0はそのまま）
        ステップ2: 10分間のウィンドウを1ポイントずつスライドさせ、ウィンドウ内の最初の有効値（>0）を取得

        0が残るため、ウィンドウ内で0をスキップして有効値を探すことになり、
        同じ値が長く続く粗い階段状パターンになります。

        例 / Example (5分間隔、window_time=10分):
        時刻:            0:00  0:05  0:10  0:15  0:20  0:25  0:30
        元データ:         65    70     0     0    75    80    85

        【ステップ1: 補間なし】
        補間なし:         65    70     0     0    75    80    85  ← 0はそのまま

        【ステップ2: ウィンドウ処理（各位置から10分間のウィンドウ、0はスキップ）】
        i=0(0:00): 初期値 → 65
        i=1(0:05): window=[70,75]     (0:05-0:15の10分間、0除外) → 最初の値=70
        i=2(0:10): window=[75,80]     (0:10-0:20の10分間、0除外) → 最初の値=75 ★
        i=3(0:15): window=[75,80]     (0:15-0:25の10分間、0除外) → 最初の値=75 ★
        i=4(0:20): window=[75,80,85]  (0:20-0:30の10分間) → 最初の値=75 ★
        i=5(0:25): window=[80,85]     (0:25-0:35の10分間) → 最初の値=80
        i=6(0:30): window=[85]        (0:30-0:40の10分間) → 最初の値=85

        最終出力:        [65, 70, 75, 75, 75, 80, 85]
        → 0の箇所では遠くの有効値（75）が取得され、同じ値が連続（★印）
        → 粗い階段状パターン（同じ値が続く）

        [Without interpolation (is_interpolate=False)]
        Step 1: No interpolation (zeros remain as-is)
        Step 2: Slide 10-minute window one point at a time, get first valid value (>0) in window

        Since zeros remain, algorithm skips zeros in window to find valid values,
        resulting in coarse step-like pattern with long consecutive identical values.

        Example (5-min interval, window_time=10min):
        Time:            0:00  0:05  0:10  0:15  0:20  0:25  0:30
        Original:         65    70     0     0    75    80    85

        [Step 1: No interpolation]
        No interp:        65    70     0     0    75    80    85  ← zeros remain

        [Step 2: Window processing (10-min window from each position, skip zeros)]
        i=0(0:00): initial → 65
        i=1(0:05): window=[70,75]     (10min 0:05-0:15, exclude 0) → first=70
        i=2(0:10): window=[75,80]     (10min 0:10-0:20, exclude 0) → first=75 ★
        i=3(0:15): window=[75,80]     (10min 0:15-0:25, exclude 0) → first=75 ★
        i=4(0:20): window=[75,80,85]  (10min 0:20-0:30) → first=75 ★
        i=5(0:25): window=[80,85]     (10min 0:25-0:35) → first=80
        i=6(0:30): window=[85]        (10min 0:30-0:40) → first=85

        Final output:    [65, 70, 75, 75, 75, 80, 85]
        → At zero positions, distant valid value (75) is retrieved, same value repeats (★)
        → Coarse step-like pattern (consecutive identical values)

        Args:
            data_file: テストデータファイル名 / Test data filename
            is_interpolate: 補間を行うかどうか / Whether to perform interpolation
            expected_invalid_points: 期待される無効データポイント数 / Expected number of invalid data points
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # 指定されたis_interpolateでFeaturesProcessを実行
        # Execute FeaturesProcess with specified is_interpolate
        processor = FeaturesProcess(is_interpolate=is_interpolate)
        result = processor.fit_transform(test_data)

        # 検証対象のキー（補間対象）
        # Keys to verify (interpolation targets)
        interpolate_keys = ['hr_mean', 'hrv_mean', 'spo2_mean']

        assert result is not None

        for key in interpolate_keys:
            assert key in result, f"Key '{key}' should be in output"

            # 各キーの0の数を数える
            # Count zeros for each key
            zero_count = sum(1 for v in result[key] if v == 0)

            # 無効データポイント数の確認
            # valid_latency=30のため、充電なし開始から30分経過するまで無効
            #
            # Verify invalid data point count
            # Due to valid_latency=30, data is invalid until 30 minutes pass without charging
            assert zero_count == expected_invalid_points, \
                f"{key} should have exactly {expected_invalid_points} zeros (invalid points), got {zero_count}"

        # 補間あり/なしの検証を行う
        # Verify with/without interpolation behavior
        # 入力データのパターン: hr=[0, 60, 0, 65, 0, 70, 0, 75, 0, 80, 0, 85, 0, 90, 0]
        # Input data pattern: hr=[0, 60, 0, 65, 0, 70, 0, 75, 0, 80, 0, 85, 0, 90, 0]
        self._verify_interpolation_behavior(test_data, result, is_interpolate, expected_invalid_points)

    def _verify_interpolation_behavior(self, test_data, result, is_interpolate, expected_invalid_points):
        """
        補間の有無による動作の違いを検証するヘルパーメソッド
        Helper method to verify behavior differences with/without interpolation

        Args:
            test_data: 入力テストデータ / Input test data
            result: FeaturesProcessの出力 / FeaturesProcess output
            is_interpolate: 補間フラグ / Interpolation flag
            expected_invalid_points: 期待される無効データポイント数 / Expected number of invalid data points
        """
        # hrの元データ（valid_latency後の有効範囲のみ）
        # Original hr data (only valid range after valid_latency)
        input_hr_valid = test_data['hr'][expected_invalid_points:]
        output_hr_valid = result['hr_mean'][expected_invalid_points:]

        # 入力データに0（欠損値）が含まれることを確認
        # Verify that input data contains zeros (missing values)
        input_zeros = sum(1 for v in input_hr_valid if v == 0)
        assert input_zeros > 0, "Input data should contain zeros for interpolation test"

        if is_interpolate:
            # 補間ありの場合: 欠損値(0)が補間により埋められることを確認
            # With interpolation: verify that missing values (0) are filled by interpolation
            # 出力に0以外の値が連続して現れる（補間により埋まった証拠）
            # Output should have consecutive non-zero values (evidence of interpolation)
            output_zeros = sum(1 for v in output_hr_valid if v == 0)
            assert output_zeros < input_zeros, \
                f"With interpolation, output should have fewer zeros than input. " \
                f"Input zeros: {input_zeros}, Output zeros: {output_zeros}"

            # 補間により値が滑らかに変化する（連続する値の差が小さい）
            # With interpolation, values change smoothly (small differences between consecutive values)
            non_zero_values = [v for v in output_hr_valid if v != 0]
            if len(non_zero_values) > 1:
                differences = [abs(non_zero_values[i+1] - non_zero_values[i])
                             for i in range(len(non_zero_values)-1)]
                max_diff = max(differences)
                # 補間により値が滑らかに変化するため、最大差分が小さくなることを期待
                # このテストデータ（data_interpolate_test.json）では、hrが5分ごとに5ずつ増加
                # (60, 65, 70, 75, 80, 85, 90)のパターンなので、補間後は差分が10未満になる
                # 注：この閾値はテストデータの特性に依存しており、補間の直接的な検証ではない
                #
                # Expect small maximum difference due to smooth interpolation
                # In this test data (data_interpolate_test.json), hr increases by 5 every 5 minutes
                # (60, 65, 70, 75, 80, 85, 90) pattern, so after interpolation differences should be < 10
                # Note: This threshold depends on test data characteristics and is not a direct verification of interpolation
                assert max_diff < 10.0, \
                    f"With interpolation, max consecutive difference should be small, got {max_diff}"
        else:
            # 補間なしの場合: smooth関数のウィンドウ処理により0が残る
            # Without interpolation: zeros remain due to smooth function window processing
            # ただし、ウィンドウ内の有効値が取得されるため、一部の0は埋まる可能性がある
            # However, some zeros may be filled as valid values in window are retrieved

            # 補間なしでも、smooth関数により同じ値が続く箇所があることを確認
            # Without interpolation, verify that some consecutive identical values exist due to smooth function
            non_zero_values = [v for v in output_hr_valid if v != 0]
            if len(non_zero_values) > 1:
                # 連続する同じ値のペアを探す
                # Find pairs of consecutive identical values
                same_value_pairs = sum(1 for i in range(len(non_zero_values)-1)
                                     if abs(non_zero_values[i+1] - non_zero_values[i]) < 0.001)
                # 補間なしの場合、smooth関数により同じ値が続く箇所がある
                # Without interpolation, smooth function causes some consecutive identical values
                assert same_value_pairs > 0, \
                    f"Without interpolation, should have some repeated values, got {same_value_pairs} pairs"

    @pytest.mark.parametrize("data_file", [
        "data_1.json",
    ])
    def test_custom_parameters(self, data_file):
        """
        カスタムパラメータでの動作確認
        Verify behavior with custom parameters

        デフォルトから変更した複数のパラメータを組み合わせても、
        正しい出力構造（必須キー）を返すことを確認する。

        Verifies that the correct output structure (required keys) is returned
        even when multiple parameters are changed from their defaults.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # カスタムパラメータでFeaturesProcessを実行
        # Execute FeaturesProcess with custom parameters
        processor = FeaturesProcess(
            smooth_window=5,
            valid_latency=20,
            HR_calibration=1.0,
            is_interpolate=False,
            interval_time=1
        )
        result = processor.fit_transform(test_data)

        # 出力が正常に生成されることを確認
        # Verify that output is generated successfully
        assert result is not None
        assert all(key in result for key in TestFeaturesProcessOutputKeys.REQUIRED_KEYS)


class TestFeaturesProcessEdgeCases:
    """
    エッジケーステスト
    Edge case tests

    特殊なケースでFeaturesProcessが正しく動作することを検証します。
    Verifies that FeaturesProcess handles special cases correctly.
    """

    @pytest.mark.parametrize("data_file", [
        "data_1.json",
    ])
    def test_all_charging_data(self, data_file):
        """
        全データが充電中の場合、validデータが0になることを確認
        Verify that valid data becomes 0 when all data is charging

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 全データが充電中のテストデータ
        # Test data where all data is charging
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # validがすべて0であることを確認
        # Verify that all valid values are 0
        assert all(v == 0 for v in result['valid']), \
            "All valid values should be 0 when all data is charging"

        # hr_meanがすべて0であることを確認
        # Verify that all hr_mean values are 0
        assert all(v == 0 for v in result['hr_mean']), \
            "All hr_mean values should be 0 when all data is charging"

    @pytest.mark.parametrize("data_file", [
        "data_2.json",
    ])
    def test_less_than_30min_valid_data(self, data_file):
        """
        有効データが30分未満の場合の動作確認
        Verify behavior when valid data is less than 30 minutes

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 有効データが30分未満のテストデータ
        # Test data with less than 30 minutes of valid data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # validデータがほとんど0であることを確認（valid_latency=30のため）
        # Verify that most valid data is 0 (due to valid_latency=30)
        valid_count = sum(1 for v in result['valid'] if v == 1)
        assert valid_count == 0, \
            f"Expected 0 valid points with less than 30min data, got {valid_count}"

    @pytest.mark.parametrize("data_file", [
        "data_3.json",
    ])
    def test_more_than_30min_valid_data(self, data_file):
        """
        有効データが30分以上の場合の動作確認
        Verify behavior when valid data is more than 30 minutes

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 有効データが30分以上のテストデータ
        # Test data with more than 30 minutes of valid data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # 最初の数ポイントは無効だが、その後は有効になることを確認
        # Verify that first few points are invalid, but later points become valid
        assert result['hr_mean'][:3] == [0, 0, 0], \
            "First 3 points should be invalid (hr_mean=0)"

        # 後半には有効なデータが存在することを確認
        # Verify that valid data exists in the latter half
        assert any(v != 0 for v in result['hr_mean'][3:]), \
            "Some hr_mean values should be non-zero after 30min of valid data"

    def test_empty_time_list(self):
        """
        空のtimeリストでの動作確認
        Verify behavior with empty time list
        """
        # 空のテストデータ
        # Empty test data
        test_data = {
            'time': [],
            'hr': [],
            'hrv': [],
            'r': [],
            'dc': [],
            'zc': [],
            'steps': [],
            'actI': [],
            'T': [],
            'sleep_f': [],
            'wearing': [],
            'chg': [],
            'lf_hf': [],
            'act_mlc': [],
            'ahi': [],
            'respirate_rate': [],
            'ppg_config_0': []
        }

        # FeaturesProcessを実行（空データではIndexErrorが発生する）
        # Execute FeaturesProcess (IndexError occurs with empty data)
        processor = FeaturesProcess()

        # 空データの場合はIndexErrorが発生することを確認
        # Verify that IndexError is raised for empty data
        with pytest.raises(IndexError):
            result = processor.fit_transform(test_data)

    @pytest.mark.parametrize("data_file", [
        "data_filtering_outliers.json",  # HR・温度の外れ値を含む / Contains HR and temperature outliers
    ])
    def test_hr_filtering(self, data_file):
        """
        心拍数のフィルタリングが正しく動作することを確認
        Verify that heart rate filtering works correctly

        preprocessing.py:140行目で定義された心拍数フィルタ（40 < hr < 150）が
        正しく適用され、範囲外の値が0に変換されることを確認する。

        Verifies that the heart rate filter defined in preprocessing.py:140 (40 < hr < 150)
        is correctly applied and out-of-range values are converted to 0.

        テストデータの特徴 / Test data characteristics:
        - data_filtering_outliers.json: 入力hrに35.0（40以下）と160.0（150以上）の外れ値を含む

        - data_filtering_outliers.json: Contains hr outliers: 35.0 (below 40) and 160.0 (above 150)

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # 入力データに範囲外の値（外れ値）が含まれることを確認
        # Verify that input data contains out-of-range values (outliers)
        input_hr_outliers = [hr for hr in test_data['hr'] if hr != 0 and not (40 < hr < 150)]
        assert len(input_hr_outliers) > 0, \
            f"Input data should contain hr values outside range (40 < hr < 150) to test filtering. " \
            f"Found none in {data_file}"

        # すべての心拍数データが「無効データ(0)」または「有効範囲(40 < hr < 150)」であることを確認
        # Verify that all heart rate data is either "invalid (0)" or "valid range (40 < hr < 150)"
        for i, hr in enumerate(result['hr_mean']):
            assert hr == 0 or (40 < hr < 150), \
                f"hr_mean[{i}] = {hr} must be either 0 (invalid) or within valid range (40 < hr < 150)"

        # 有効データ（0以外）が少なくとも1つ含まれることを確認 (フィルタリング動作のテストを保証)
        # Verify that at least one valid data point (non-zero) exists (ensures filtering is tested)
        valid_data = [hr for hr in result['hr_mean'] if hr != 0]
        assert len(valid_data) > 0, \
            f"Expected at least one valid hr_mean value, but all values are 0. " \
            f"This fixture ({data_file}) should produce valid data to test hr_filtering."

    @pytest.mark.parametrize("data_file", [
        "data_filtering_outliers.json",  # HR・温度の外れ値を含む / Contains HR and temperature outliers
    ])
    def test_temperature_filtering(self, data_file):
        """
        温度のフィルタリングが正しく動作することを確認
        Verify that temperature filtering works correctly

        preprocessing.py:139行目で定義された温度フィルタ（20 < T < 50）が
        正しく適用され、範囲外の値が0に変換されることを確認する。

        Verifies that the temperature filter defined in preprocessing.py:139 (20 < T < 50)
        is correctly applied and out-of-range values are converted to 0.

        テストデータの特徴 / Test data characteristics:
        - data_filtering_outliers.json: 入力Tに15.5（20未満）と55.0（50以上）の外れ値を含む

        - data_filtering_outliers.json: Contains T outliers: 15.5 (below 20) and 55.0 (above 50)

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # テストデータを読み込む
        # Load test data
        test_data = load_test_data(data_file)

        # FeaturesProcessを実行
        # Execute FeaturesProcess
        processor = FeaturesProcess()
        result = processor.fit_transform(test_data)

        # 入力データに範囲外の値（外れ値）が含まれることを確認
        # Verify that input data contains out-of-range values (outliers)
        input_temp_outliers = [temp for temp in test_data['T'] if temp != 0 and not (20 < temp < 50)]
        assert len(input_temp_outliers) > 0, \
            f"Input data should contain T values outside range (20 < T < 50) to test filtering. " \
            f"Found none in {data_file}"

        # すべての温度データが「無効データ(0)」または「有効範囲(20 < T < 50)」であることを確認
        # Verify that all temperature data is either "invalid (0)" or "valid range (20 < T < 50)"
        for i, temp in enumerate(result['T']):
            assert temp == 0 or (20 < temp < 50), \
                f"T[{i}] = {temp} must be either 0 (invalid) or within valid range (20 < T < 50)"

        # 有効データ（0以外）が少なくとも1つ含まれることを確認 (フィルタリング動作のテストを保証)
        # Verify that at least one valid data point (non-zero) exists (ensures filtering is tested)
        valid_data = [temp for temp in result['T'] if temp != 0]
        assert len(valid_data) > 0, \
            f"Expected at least one valid T value, but all values are 0. " \
            f"This fixture ({data_file}) should produce valid data to test temperature_filtering."


if __name__ == "__main__":
    # テストを実行
    # Run tests
    pytest.main([__file__, "-v"])
