"""
ActivityModelクラスのテストコード
Test code for ActivityModel class

このファイルはSOXAI_SDK/activity_model.py::ActivityModelクラスの動作を検証します。
This file validates the behavior of the ActivityModel class in SOXAI_SDK/activity_model.py.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import json
import numpy as np
import pandas as pd
from SOXAI_SDK.activity_model import ActivityModel

# ActivityModelの出力キー定義
ACTIVITY_MODEL_DETAIL_KEYS = ['time', 'act_mlc', 'steps', 'calorie']
ACTIVITY_MODEL_DAILY_INFO_KEYS = [
    "activity_score",
    "activity_steps",
    "activity_calories",
    "activity_ree_calories",
]

# テストデータの読み込み用ヘルパー関数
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
    filepath = os.path.join(current_dir, 'json', 'activity', filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Test data file not found: {filepath}")
    with open(filepath, 'r') as f:
        data = json.load(f)

    # 時刻データをISO文字列からTimestamp型に変換
    if 'time' in data:
        data['time'] = [pd.Timestamp(t) for t in data['time']]

    return data

def run_activity_model_only(preprocessed_data, user_info=None, interval_time=5):
    """
    前処理済みデータから直接ActivityModelを実行（単体テスト用）
    Run ActivityModel directly from preprocessed data (for unit tests)

    Args:
        preprocessed_data: 前処理済みデータ辞書 / Preprocessed data dictionary
        user_info: ユーザー情報 / User info dict
        interval_time: データ間隔（分） / Data interval in minutes

    Returns:
        tuple: (features, daily_info, categories) ActivityModelからの出力 / Output from ActivityModel
    """
    model = ActivityModel(user_info=user_info, interval_time=interval_time)
    model.fit(preprocessed_data)
    features, daily_info, categories = model.transform(preprocessed_data)
    return features, daily_info, categories

class TestActivityModelOutputKeys:
    """
    出力キー検証テスト
    Output key validation tests

    ActivityModelの出力に必要なキーが含まれていることを検証します。
    Verifies that the ActivityModel output contains the required keys.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_activity_data_1.json",
    ])
    def test_detail_keys_present(self, data_file):
        test_data = load_test_data(data_file)
        features, _, _ = run_activity_model_only(test_data)
        for key in ACTIVITY_MODEL_DETAIL_KEYS:
            assert key in features, f"Required detail key '{key}' is missing from output"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_activity_data_1.json",
    ])
    def test_daily_info_keys_present(self, data_file):
        test_data = load_test_data(data_file)
        _, daily_info, _ = run_activity_model_only(test_data)
        for key in ACTIVITY_MODEL_DAILY_INFO_KEYS:
            assert key in daily_info, f"Required daily_info key '{key}' is missing from output"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_activity_data_1.json",
    ])
    def test_detail_keys_structure(self, data_file):
        test_data = load_test_data(data_file)
        features, _, _ = run_activity_model_only(test_data)
        for key in ACTIVITY_MODEL_DETAIL_KEYS:
            assert key in features, f"Main detail key '{key}' is missing from output"
            assert isinstance(features[key], list), f"Detail {key} should be a list"

    @pytest.mark.parametrize("data_file", [
        "preprocessed_activity_data_1.json",
    ])
    def test_daily_info_structure(self, data_file):
        test_data = load_test_data(data_file)
        _, daily_info, _ = run_activity_model_only(test_data)
        assert len(daily_info.keys()) == len(ACTIVITY_MODEL_DAILY_INFO_KEYS), \
            f"Expected {len(ACTIVITY_MODEL_DAILY_INFO_KEYS)} daily_info keys, got {len(daily_info.keys())}: {list(daily_info.keys())}"

class TestActivityModelCategories:
    """
    カテゴリ抽出テスト
    Category extraction tests

    ActivityModelのカテゴリ抽出機能が正しく動作することを検証します。
    Verifies that ActivityModel's category extraction works correctly.
    """

    @pytest.mark.parametrize("data_file", [
        "preprocessed_activity_data_1.json",
    ])
    def test_categories_structure(self, data_file):
        test_data = load_test_data(data_file)
        _, _, categories = run_activity_model_only(test_data)
        assert isinstance(categories, list), "Categories should be a list"
        if categories:
            for cat in categories:
                assert "start_time" in cat
                assert "end_time" in cat
                assert "type" in cat
                assert "calories" in cat

class TestActivityModelParameters:
    """
    パラメータ別動作確認テスト
    Parameter-specific behavior tests

    異なるパラメータ設定でActivityModelが正しく動作することを検証します。
    Verifies that ActivityModel works correctly with different parameter settings.
    """

    @pytest.mark.parametrize("data_file, interval_time", [
        ("preprocessed_activity_data_1.json", 5),
        ("preprocessed_activity_data_2.json", 1),
    ])
    def test_interval_time_parameter(self, data_file, interval_time):
        test_data = load_test_data(data_file)
        features, daily_info, categories = run_activity_model_only(test_data, interval_time=interval_time)
        assert features is not None
        assert daily_info is not None
        assert categories is not None
        assert len(features['time']) > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])