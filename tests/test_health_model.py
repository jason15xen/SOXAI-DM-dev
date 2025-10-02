"""
HealthModelクラスのテストコード
Test code for HealthModel class

このファイルはSOXAI_SDK/health_model.py::HealthModelクラスの動作を検証します。
This file validates the behavior of the HealthModel class in SOXAI_SDK/health_model.py.
"""

import pytest
import json
import os
import numpy as np
import pandas as pd
from SOXAI_SDK.health_model import HealthModel
from SOXAI_SDK.health_model_bk import HealthModel as HealthModelBk


# HealthModelの出力キー定義（モジュールレベル定数）
# Define HealthModel output keys (module-level constants)
HEALTH_MODEL_DETAIL_KEYS = ['time', 'hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']
HEALTH_MODEL_DAILY_INFO_KEYS = [
    "health_score",
    "health_hr",
    "health_hr_min",
    "health_hr_max",
    "health_hrv",
    "health_hrv_min",
    "health_hrv_max",
    "health_stress",
    "health_stress_min",
    "health_stress_max",
    "health_spo2",
    "health_spo2_min",
    "health_spo2_max",
    "health_temperature",
    "health_temperature_min",
    "health_temperature_max",
    "health_blood_pressure",
]


# テストデータの読み込み用ヘルパー関数
# Helper function to load test data
def load_test_data(filename):
    """
    前処理済みJSONテストデータを読み込む
    Load preprocessed JSON test data

    Args:
        filename: テストデータファイル名 / Test data filename

    Returns:
        dict: テストデータ / Test data

    Raises:
        FileNotFoundError: テストデータファイルが見つからない場合 / If test data file is not found
    """
    current_dir = os.path.dirname(__file__)
    filepath = os.path.join(current_dir, 'json', 'health', filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Test data file not found: {filepath}")
    with open(filepath, 'r') as f:
        data = json.load(f)

    # 時刻データをISO文字列からTimestamp型に変換
    # Convert time data from ISO string to Timestamp
    if 'time' in data:
        data['time'] = [pd.Timestamp(t) for t in data['time']]

    return data


def run_health_model_only(preprocessed_data, model_class, interval_time=5, is_interpolate=True):
    """
    前処理済みデータから直接HealthModelを実行（単体テスト用）
    Run HealthModel directly from preprocessed data (for unit tests)

    Args:
        preprocessed_data: 前処理済みデータ辞書 / Preprocessed data dictionary
        model_class: HealthModelクラス / HealthModel class
        interval_time: データ間隔（分） / Data interval in minutes
        is_interpolate: 補間を行うかどうか / Whether to perform interpolation

    Returns:
        tuple: (features, daily_info) HealthModelからの出力 / Output from HealthModel
    """
    # HealthModelBkは__init__にパラメータを取らない
    # HealthModelBk does not take parameters in __init__
    if model_class is HealthModelBk:
        health = model_class()
    else:
        health = model_class(interval_time=interval_time, is_interpolate=is_interpolate)

    # 前処理済みデータを直接HealthModelに渡す
    # Pass preprocessed data directly to HealthModel
    health.fit(preprocessed_data)
    features, daily_info = health.transform(preprocessed_data)
    return features, daily_info


class TestHealthModelBackwardCompatibility:
    """
    後方互換性テスト
    Backward compatibility tests

    health_model.py::HealthModelとhealth_model_bk.py::HealthModelBkが
    同じ設定で同じ出力を生成することを検証します。

    Verifies that health_model.py::HealthModel and health_model_bk.py::HealthModelBk
    produce the same output with the same configuration.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_1_interpolated.json",  # 全データが充電中 / All data charging
        "preprocessed_data_2_interpolated.json",  # 有効データが30分未満 / Valid data less than 30 minutes
        "preprocessed_data_3_interpolated.json",  # 有効データが30分以上 / Valid data more than 30 minutes
        "preprocessed_data_4_interpolated.json",  # 有効データが30分以上 / Valid data more than 30 minutes
    ])
    def test_same_output_as_legacy(self, data_file):
        """
        旧バージョンと新バージョンで同じ出力が得られることを確認
        Verify that the new version produces the same output as the legacy version

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # 旧バージョン（HealthModelBk）
        # Legacy version (HealthModelBk)
        np.random.seed(42)
        features_legacy, daily_info_legacy = run_health_model_only(test_data, HealthModelBk)

        # 新バージョン（HealthModel）
        # New version (HealthModel)
        np.random.seed(42)
        features_new, daily_info_new = run_health_model_only(test_data, HealthModel)

        # featuresの比較 / Compare features
        self._compare_features(features_new, features_legacy, data_file)

        # daily_infoの比較 / Compare daily_info
        self._compare_daily_info(daily_info_new, daily_info_legacy, data_file)

    def _compare_features(self, features_new, features_legacy, test_name):
        """
        2つのHealthModel出力のfeaturesを比較
        Compare features from two HealthModel outputs

        Args:
            features_new: 新バージョンのfeatures / Features from new version
            features_legacy: 旧バージョンのfeatures / Features from legacy version
            test_name: テスト名（エラーメッセージ用） / Test name (for error messages)
        """
        # キーの一致を確認 / Verify keys match
        assert set(features_new.keys()) == set(features_legacy.keys()), \
            f"Feature keys mismatch for {test_name}"

        # 各キーの値を比較 / Compare values for each key
        for key in HEALTH_MODEL_DETAIL_KEYS:
            if key == 'time':
                # 時刻値は正確に一致する必要がある / Time values should match exactly
                assert features_new[key] == features_legacy[key], \
                    f"Time mismatch in detail for {test_name}"
            else:
                # 数値の場合、numpy配列比較を使用 / For numeric values, use numpy array comparison
                arr_new = np.array(features_new[key])
                arr_legacy = np.array(features_legacy[key])

                # 配列の形状が一致することを確認 / Check array shapes match
                assert arr_new.shape == arr_legacy.shape, \
                    f"Shape mismatch for {key} in {test_name}: {arr_new.shape} vs {arr_legacy.shape}"

                # 配列が完全一致することを確認（NaN同士も等しいとみなす）
                # Verify arrays are exactly equal (NaN == NaN)
                np.testing.assert_allclose(
                    arr_new, arr_legacy,
                    rtol=0,      # 相対誤差を許容しない / No relative tolerance
                    atol=0,      # 絶対誤差を許容しない / No absolute tolerance
                    equal_nan=True,  # NaN同士を等しいとみなす / Treat NaN as equal
                    err_msg=f"Value mismatch for {key} in {test_name}"
                )

    def _compare_daily_info(self, daily_info_new, daily_info_legacy, test_name):
        """
        2つのHealthModel出力のdaily_infoを比較
        Compare daily_info from two HealthModel outputs

        Args:
            daily_info_new: 新バージョンのdaily_info / Daily info from new version
            daily_info_legacy: 旧バージョンのdaily_info / Daily info from legacy version
            test_name: テスト名（エラーメッセージ用） / Test name (for error messages)
        """
        # キーの一致を確認 / Verify keys match
        assert set(daily_info_new.keys()) == set(daily_info_legacy.keys()), \
            f"Daily info keys mismatch for {test_name}"

        # 各キーの値を比較 / Compare values for each key
        for key in HEALTH_MODEL_DAILY_INFO_KEYS:
            value_new = daily_info_new[key]
            value_legacy = daily_info_legacy[key]

            # 数値の場合、完全一致を確認（NaN同士も等しいとみなす）
            # For numeric values, verify exact equality (NaN == NaN)
            if isinstance(value_new, (int, float, np.integer, np.floating)):
                if isinstance(value_new, float) or isinstance(value_legacy, float):
                    # 浮動小数点数は完全一致を確認（許容誤差なし）
                    # Verify exact match for floats (no tolerance)
                    assert np.isclose(value_new, value_legacy, rtol=0, atol=0, equal_nan=True), \
                        f"Daily info mismatch for {key} in {test_name}: {value_new} vs {value_legacy}"
                else:
                    assert value_new == value_legacy, \
                        f"Daily info mismatch for {key} in {test_name}: {value_new} vs {value_legacy}"
            else:
                assert value_new == value_legacy, \
                    f"Daily info mismatch for {key} in {test_name}: {value_new} vs {value_legacy}"


class TestHealthModelOutputKeys:
    """
    出力キー検証テスト
    Output key validation tests

    HealthModelの出力に必要なキーが含まれていることを検証します。
    Verifies that the HealthModel output contains the required keys.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_detail_keys_present(self, data_file):
        """
        必須detailキーが出力に含まれることを確認
        Verify that required detail keys are present in the output

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # 必須キーがすべて存在することを確認
        # Verify all required keys are present
        for key in HEALTH_MODEL_DETAIL_KEYS:
            assert key in features, f"Required detail key '{key}' is missing from output"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_daily_info_keys_present(self, data_file):
        """
        必須daily_infoキーが出力に含まれることを確認
        Verify that required daily_info keys are present in the output

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        _, daily_info = run_health_model_only(test_data, HealthModel)

        # 必須キーがすべて存在することを確認
        # Verify all required keys are present
        for key in HEALTH_MODEL_DAILY_INFO_KEYS:
            assert key in daily_info, f"Required daily_info key '{key}' is missing from output"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_detail_keys_structure(self, data_file):
        """
        detail出力の構造が正しいことを確認
        Verify that detail output structure is correct

        filter_valid()を通過するため、全てのfeatureキーが含まれますが、
        HealthModelの主要キーが存在し、リスト型であることを確認します。

        Since it passes through filter_valid(), all feature keys are included,
        but we verify that HealthModel's main keys exist and are of list type.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # 主要キーが存在し、リスト型であることを確認
        # Verify main keys exist and are of list type
        for key in HEALTH_MODEL_DETAIL_KEYS:
            assert key in features, f"Main detail key '{key}' is missing from output"
            assert isinstance(features[key], list), f"Detail {key} should be a list"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_daily_info_structure(self, data_file):
        """
        daily_info出力の構造が正しいことを確認
        Verify that daily_info output structure is correct

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        _, daily_info = run_health_model_only(test_data, HealthModel)

        # daily_infoキー数が期待値と一致することを確認
        # Verify daily_info key count matches expectation
        assert len(daily_info.keys()) == len(HEALTH_MODEL_DAILY_INFO_KEYS), \
            f"Expected {len(HEALTH_MODEL_DAILY_INFO_KEYS)} daily_info keys, got {len(daily_info.keys())}: {list(daily_info.keys())}"


class TestHealthModelParameters:
    """
    パラメータ別動作確認テスト
    Parameter-specific behavior tests

    異なるパラメータ設定でHealthModelが正しく動作することを検証します。
    Verifies that HealthModel works correctly with different parameter settings.
    """

    @pytest.mark.parametrize("data_file, interval_time", [
        ("preprocessed_data_1min_interval_interpolated.json", 1),
        ("preprocessed_data_4_interpolated.json", 5),
    ])
    def test_interval_time_parameter(self, data_file, interval_time):
        """
        interval_timeパラメータが正しく機能することを確認
        Verify that the interval_time parameter works correctly

        Args:
            data_file: テストデータファイル名 / Test data filename
            interval_time: インターバル時間（分） / Interval time in minutes
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # 指定されたinterval_timeでHealthModelを実行
        # Execute HealthModel with specified interval_time
        features, daily_info = run_health_model_only(test_data, HealthModel, interval_time=interval_time)

        # 出力が正常に生成されることを確認
        # Verify that output is generated successfully
        assert features is not None
        assert daily_info is not None
        assert len(features['time']) > 0

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_1min_interval_no_interpolate.json",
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
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # カスタムパラメータでHealthModelを実行
        # Execute HealthModel with custom parameters
        features, daily_info = run_health_model_only(
            test_data, HealthModel,
            interval_time=1,
            is_interpolate=False
        )

        # 出力が正常に生成されることを確認
        # Verify that output is generated successfully
        assert features is not None
        assert daily_info is not None
        assert all(key in features for key in HEALTH_MODEL_DETAIL_KEYS)
        assert all(key in daily_info for key in HEALTH_MODEL_DAILY_INFO_KEYS)

    def test_is_interpolate_calls_interp_zero(self):
        """
        is_interpolateパラメータによって_interp_zeroメソッドが呼び出されることを確認
        Verify that _interp_zero method is called based on is_interpolate parameter

        is_interpolate=Trueのとき、_interp_zeroが1回以上呼び出されることを確認
        is_interpolate=Falseのとき、_interp_zeroが呼び出されないことを確認

        When is_interpolate=True, verify _interp_zero is called at least once
        When is_interpolate=False, verify _interp_zero is not called
        """
        from unittest.mock import patch

        # テストデータを読み込む
        # Load test data
        test_data = load_test_data("preprocessed_data_4_interpolated.json")

        # is_interpolate=Trueの場合、_interp_zeroが呼び出されることを確認
        # Verify _interp_zero is called when is_interpolate=True
        with patch.object(HealthModel, '_interp_zero', wraps=HealthModel._interp_zero) as mock_interp:
            health = HealthModel(interval_time=5, is_interpolate=True)
            health.fit(test_data)

            # _interp_zeroが1回以上呼び出されたことを確認
            # Verify _interp_zero was called at least once
            assert mock_interp.call_count > 0, \
                f"_interp_zero should be called at least once when is_interpolate=True, but was called {mock_interp.call_count} times"

        # is_interpolate=Falseの場合、_interp_zeroが呼び出されないことを確認
        # Verify _interp_zero is not called when is_interpolate=False
        with patch.object(HealthModel, '_interp_zero', wraps=HealthModel._interp_zero) as mock_interp:
            health = HealthModel(interval_time=5, is_interpolate=False)
            health.fit(test_data)

            # _interp_zeroが呼び出されなかったことを確認
            # Verify _interp_zero was not called
            assert mock_interp.call_count == 0, \
                f"_interp_zero should not be called when is_interpolate=False, but was called {mock_interp.call_count} times"


class TestHealthModelFiltering:
    """
    フィルタリング機能テスト
    Filtering functionality tests

    HealthModelのフィルタリング機能が正しく動作することを検証します。
    Verifies that HealthModel's filtering functionality works correctly.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_filtering_outliers_interpolated.json",  # HR・温度の外れ値を含む / Contains HR and temperature outliers
    ])
    def test_hr_filtering(self, data_file):
        """
        心拍数のフィルタリングが正しく動作することを確認
        Verify that heart rate filtering works correctly

        health_model.py:35行目で定義された心拍数フィルタ（40 < hr < 150）が
        正しく適用され、範囲外の値が0に変換されることを確認する。

        Verifies that the heart rate filter defined in health_model.py:35 (40 < hr < 150)
        is correctly applied and out-of-range values are converted to 0.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # すべての心拍数データが有効範囲内またはNaNであることを確認
        # Verify that all heart rate data is within valid range or NaN
        for i, hr in enumerate(features['hr_mean']):
            if not np.isnan(hr):
                assert 40 < hr < 150, \
                    f"hr_mean[{i}] = {hr} must be within valid range (40 < hr < 150) or NaN"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_filtering_outliers_interpolated.json",  # HR・温度の外れ値を含む / Contains HR and temperature outliers
    ])
    def test_temperature_filtering(self, data_file):
        """
        温度のフィルタリングが正しく動作することを確認
        Verify that temperature filtering works correctly

        health_model.py:34行目で定義された温度フィルタ（30 < T < 50）が
        正しく適用され、範囲外の値が0に変換されることを確認する。

        Verifies that the temperature filter defined in health_model.py:34 (30 < T < 50)
        is correctly applied and out-of-range values are converted to 0.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # すべての温度データが有効範囲内またはNaNであることを確認
        # Verify that all temperature data is within valid range or NaN
        for i, temp in enumerate(features['T']):
            if not np.isnan(temp):
                assert 30 < temp < 50, \
                    f"T[{i}] = {temp} must be within valid range (30 < T < 50) or NaN"


class TestHealthModelStress:
    """
    ストレススコア機能テスト
    Stress score functionality tests

    HealthModelのストレススコア計算が正しく動作することを検証します。
    Verifies that HealthModel's stress score calculation works correctly.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_stress_score_calculation(self, data_file):
        """
        ストレススコアが正しく計算されることを確認
        Verify that stress score is calculated correctly

        ストレススコアは0-100の範囲内であることを確認します。
        Verifies that stress score is within the range 0-100.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, daily_info = run_health_model_only(test_data, HealthModel)

        # ストレスデータが存在することを確認
        # Verify stress data exists
        assert 'stress' in features
        assert 'health_stress' in daily_info

        # ストレススコアが0-100の範囲内であることを確認
        # Verify stress score is within 0-100 range
        for stress_val in features['stress']:
            if not np.isnan(stress_val):
                assert 0 <= stress_val <= 100, \
                    f"Stress value {stress_val} should be between 0 and 100"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_1_interpolated.json",  # lf_hfを含む / Contains lf_hf
    ])
    def test_stress_with_lf_hf(self, data_file):
        """
        lf_hfデータがある場合のストレス計算を確認
        Verify stress calculation when lf_hf data is present

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # lf_hfデータが含まれることを確認
        # Verify lf_hf data is present
        assert 'lf_hf' in test_data

        # HealthModelを実行
        # Execute HealthModel
        features, daily_info = run_health_model_only(test_data, HealthModel)

        # ストレスデータが計算されることを確認
        # Verify stress data is calculated
        assert 'stress' in features
        assert 'health_stress' in daily_info


class TestHealthModel1MinuteData:
    """
    1分データ処理テスト
    1-minute data processing tests

    1分間隔のデータが正しく処理され、全データポイントが出力されることを検証します。
    Verifies that 1-minute interval data is processed correctly and all data points are output.
    """

    @pytest.mark.parametrize("data_file, interval_time", [
        ("preprocessed_data_1min_interval_interpolated.json", 1),
    ])
    def test_1min_data_all_points_preserved(self, data_file, interval_time):
        """
        1分データの全ポイントが保持されることを確認
        Verify that all data points are preserved for 1-minute data

        raw dataの全ての1分データが出力に含まれることを検証します。
        時系列データとしては全ポイントが出力されるべきです。

        Verifies that all 1-minute data from raw data is included in the output.
        All points should be output as time-series data.

        Args:
            data_file: テストデータファイル名 / Test data filename
            interval_time: データ間隔（分） / Data interval in minutes
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)
        input_data_points = len(test_data['time'])

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel, interval_time=interval_time)

        # 出力データポイント数が入力と一致することを確認
        # Verify output data points match input
        output_data_points = len(features['time'])
        assert output_data_points == input_data_points, \
            f"Output should have {input_data_points} points, but got {output_data_points}"

        # 時刻のポイント数が一致することを確認（型の違いは許容）
        # Verify time point count matches (allow type differences)
        assert len(features['time']) == len(test_data['time']), \
            "Time point count should be preserved in output"


class TestHealthModelEdgeCases:
    """
    エッジケーステスト
    Edge case tests

    特殊なケースでHealthModelが正しく動作することを検証します。
    Verifies that HealthModel handles special cases correctly.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_1_interpolated.json",
    ])
    def test_all_charging_data(self, data_file):
        """
        全データが充電中の場合、全値がNaNになることを確認
        Verify that all values become NaN when all data is charging

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 全データが充電中の前処理済みテストデータ
        # Preprocessed test data where all data is charging
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # すべてのキー（time以外）の値がNaNであることを確認
        # Verify that all values (except time) are NaN
        for key in ['hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']:
            assert all(np.isnan(v) for v in features[key]), \
                f"All {key} values should be NaN when all data is charging"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_2_interpolated.json",
    ])
    def test_less_than_30min_valid_data(self, data_file):
        """
        有効データが30分未満の場合、全値がNaNになることを確認
        Verify that all values become NaN when valid data is less than 30 minutes

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 有効データが30分未満の前処理済みテストデータ
        # Preprocessed test data with less than 30 minutes of valid data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # すべてのキー（time以外）の値がNaNであることを確認
        # Verify that all values (except time) are NaN
        for key in ['hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']:
            assert all(np.isnan(v) for v in features[key]), \
                f"All {key} values should be NaN for data less than 30 min"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_3_interpolated.json",
    ])
    def test_partial_charging_data(self, data_file):
        """
        部分的に充電中のデータでテスト（最初の3ポイントが充電中、残りは有効）
        Test with partial charging data (first 3 points charging, rest valid)

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 部分的に充電中の前処理済みテストデータ
        # Preprocessed test data with partial charging
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # 最初の3ポイントは無効（NaN）であるべき
        # First 3 points should be invalid (NaN)
        for key in ['hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']:
            for i in range(3):
                assert np.isnan(features[key][i]), \
                    f"First 3 values in {key} should be NaN"

        # 残りのポイントは有効（NaNでない）であるべき
        # Remaining points should be valid (not NaN)
        for key in ['hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']:
            assert any(not np.isnan(v) for v in features[key][3:]), \
                f"Values after index 3 in {key} should have some non-NaN values"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_valid_continuous_data(self, data_file):
        """
        有効な連続データでテスト（すべての値が有効であるべき）
        Test with valid continuous data (all values should be valid)

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 有効な連続データの前処理済みテストデータ
        # Preprocessed test data with valid continuous data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # すべてのキー（time以外）の値が有効（NaNでない）であることを確認
        # Verify that all values (except time) are valid (not NaN)
        for key in ['hr_mean', 'hrv_mean', 'spo2_100', 'stress', 'T']:
            assert all(not np.isnan(v) for v in features[key]), \
                f"All {key} values should be valid (not NaN) for continuous valid data"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_spo2_score_range(self, data_file):
        """
        spo2_100スコアが正しい範囲（85-100）内であることを確認
        Verify that spo2_100 score is within correct range (85-100)

        spo2_100は酸素飽和度を100点満点のスコアに変換したものです。
        85点未満になる場合は0に、100点以上になる場合は99に制限されます。

        spo2_100 is the oxygen saturation converted to a score out of 100.
        Values below 85 are set to 0, and values above 100 are limited to 99.

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        features, _ = run_health_model_only(test_data, HealthModel)

        # spo2_100が正しい範囲内であることを確認
        # Verify spo2_100 is within correct range
        for spo2_val in features['spo2_100']:
            if not np.isnan(spo2_val):
                assert (85 <= spo2_val <= 100) or spo2_val == 0, \
                    f"spo2_100 value {spo2_val} should be 0 or between 85 and 100"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_data_4_interpolated.json",
    ])
    def test_daily_info_numeric_types(self, data_file):
        """
        daily_infoのすべての値が数値型であることを確認
        Verify that all daily_info values are numeric types

        Args:
            data_file: テストデータファイル名 / Test data filename
        """
        # 前処理済みテストデータを読み込む
        # Load preprocessed test data
        test_data = load_test_data(data_file)

        # HealthModelを実行
        # Execute HealthModel
        _, daily_info = run_health_model_only(test_data, HealthModel)

        # すべての値が数値型であることを確認
        # Verify all values are numeric types
        for key, value in daily_info.items():
            assert isinstance(value, (int, float, np.integer, np.floating)), \
                f"Daily info {key} should be numeric, got {type(value)}"


if __name__ == "__main__":
    # テストを実行
    # Run tests
    pytest.main([__file__, "-v"])
