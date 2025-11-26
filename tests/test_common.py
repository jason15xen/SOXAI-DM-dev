import pytest
import pandas as pd
import numpy as np
from SOXAI_SDK import convert_to_ML_feature, rename_df_column


class TestConvertToMLFeature:
    """Test for convert_to_ML_feature / convert_to_ML_featureのテスト"""

    def get_sample_influx_data_complete(self):
        """Sample data with all columns / 全カラムが揃っているサンプルデータ"""
        return {
            "_time": [1704067200, 1704067260, 1704067320],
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
        }

    def test_convert_to_ml_feature_influx_complete_data(self):
        """influx_db=True: When all columns are present / 全カラムが揃っている場合"""
        input_data = self.get_sample_influx_data_complete()
        result = convert_to_ML_feature(input_data, influx_db=True)

        # Expected columns / 期待されるカラム
        expected_columns = [
            "time", "hr", "hrv", "r", "dc", "zc", "steps", "actI",
            "T", "sleep_f", "wearing", "chg", "lf_hf",
            "act_mlc", "respirate_rate", "ahi", "ppg_config_0",
        ]

        # All columns exist / 全カラムが存在する
        for col in expected_columns:
            assert col in result, f"Column {col} not found in result"

        # Values are correctly converted / 値が正しく変換されている
        assert result["time"] == input_data["_time"]
        assert result["actI"] == input_data["acti"]
        assert result["T"] == input_data["temperature"]
        assert result["wearing"] == input_data["wearing_f"]

    def test_convert_to_ml_feature_non_influx_complete_data(self):
        """influx_db=False: When all columns are present / 全カラムが揃っている場合"""
        input_data = {
            "time": [1704067200, 1704067260, 1704067320],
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
        }
        result = convert_to_ML_feature(input_data, influx_db=False)

        # Expected columns / 期待されるカラム
        expected_columns = [
            "time", "hr", "hrv", "r", "dc", "zc", "steps", "actI",
            "T", "sleep_f", "wearing", "chg",
        ]

        # All columns exist / 全カラムが存在する
        for col in expected_columns:
            assert col in result, f"Column {col} not found in result"

        # Values are correctly converted / 値が正しく変換されている
        assert result["actI"] == input_data["acti"]
        assert result["T"] == input_data["temperature"]
        assert result["wearing"] == input_data["wearing_f"]


class TestRenameDfColumn:
    """Test for rename_df_column (function added after refactoring)
    rename_df_columnのテスト（リファクタリング後に追加される関数）
    """

    def test_rename_df_column_basic(self):
        """Basic column name conversion / 基本的なカラム名変換"""
        df = pd.DataFrame({
            "_time": [1, 2, 3],
            "hr": [60, 70, 80],
            "hrv": [50, 55, 60],
        })
        select_features = ["_time", "hr", "hrv"]
        output_features = ["time", "heart_rate", "heart_rate_variability"]

        result = rename_df_column(df, select_features, output_features)

        assert list(result.columns) == output_features
        assert result["time"].tolist() == [1, 2, 3]
        assert result["heart_rate"].tolist() == [60, 70, 80]

    def test_rename_df_column_with_missing_columns(self):
        """Fill missing columns with NaN / 欠けているカラムがある場合、NaNで埋める"""
        df = pd.DataFrame({
            "_time": [1, 2, 3],
            "hr": [60, 70, 80],
            # "hrv" is missing
        })
        select_features = ["_time", "hr", "hrv"]
        output_features = ["time", "heart_rate", "heart_rate_variability"]

        result = rename_df_column(df, select_features, output_features)

        assert list(result.columns) == output_features
        assert result["time"].tolist() == [1, 2, 3]
        assert result["heart_rate"].tolist() == [60, 70, 80]
        assert all(pd.isna(result["heart_rate_variability"]))

    def test_rename_df_column_batch_processing_features(self):
        """Actual column conversion used in batch_processing / batch_processingで使用される実際のカラム変換"""
        db_features = [
            "_time", "hr", "hrv", "r", "dc", "zc", "steps", "acti",
            "temperature", "sleep_f", "wearing_f", "chg", "lf_hf",
            "act_mlc", "ahi", "respirate_rate", "ppg_config_0",
        ]
        python_features = [
            "time", "hr", "hrv", "r", "dc", "zc", "steps", "actI",
            "T", "sleep_f", "wearing", "chg", "lf_hf",
            "act_mlc", "ahi", "respirate_rate", "ppg_config_0",
        ]

        df = pd.DataFrame({
            "_time": [1704067200],
            "hr": [70],
            "hrv": [50],
            "r": [100],
            "dc": [10],
            "zc": [5],
            "steps": [1000],
            "acti": [50],
            "temperature": [36.5],
            "sleep_f": [1],
            "wearing_f": [1],
            "chg": [0],
            "lf_hf": [1.5],
            "act_mlc": [2],
            "ahi": [0.5],
            "respirate_rate": [16],
            "ppg_config_0": [1],
        })

        result = rename_df_column(df, db_features, python_features)

        assert list(result.columns) == python_features
        assert result["actI"].tolist() == [50]
        assert result["T"].tolist() == [36.5]
        assert result["wearing"].tolist() == [1]

    def test_rename_df_column_with_missing_influx_columns(self):
        """When some columns are missing from InfluxDB / InfluxDBから一部カラムが欠けている場合"""
        db_features = [
            "_time", "hr", "hrv", "r", "dc", "zc", "steps", "acti",
            "temperature", "sleep_f", "wearing_f", "chg", "lf_hf",
            "act_mlc", "ahi", "respirate_rate", "ppg_config_0",
        ]
        python_features = [
            "time", "hr", "hrv", "r", "dc", "zc", "steps", "actI",
            "T", "sleep_f", "wearing", "chg", "lf_hf",
            "act_mlc", "ahi", "respirate_rate", "ppg_config_0",
        ]

        # Data with some columns missing / 一部カラムが欠けているデータ
        df = pd.DataFrame({
            "_time": [1704067200],
            "hr": [70],
            "hrv": [50],
            "r": [100],
            "dc": [10],
            "zc": [5],
            "steps": [1000],
            "acti": [50],
            "temperature": [36.5],
            "sleep_f": [1],
            "wearing_f": [1],
            "chg": [0],
            "lf_hf": [1.5],
            "act_mlc": [2],
            # "ahi", "respirate_rate", "ppg_config_0" are missing
        })

        result = rename_df_column(df, db_features, python_features)

        assert list(result.columns) == python_features
        assert all(pd.isna(result["ahi"]))
        assert all(pd.isna(result["respirate_rate"]))
        assert all(pd.isna(result["ppg_config_0"]))


class TestConvertToMLFeatureWithMissingColumns:
    """Test for convert_to_ML_feature with missing columns (after refactoring)
    convert_to_ML_featureの欠けているカラム対応テスト（リファクタリング後）
    """

    def test_convert_to_ml_feature_influx_missing_columns(self):
        """influx_db=True: No error even when some columns are missing / 一部カラムが欠けている場合もエラーにならない"""
        input_data = {
            "_time": [1704067200, 1704067260, 1704067320],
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
            # "ahi", "respirate_rate", "ppg_config_0" are missing
        }
        result = convert_to_ML_feature(input_data, influx_db=True)

        # Missing columns are filled with NaN / 欠けていたカラムがNaNで埋められている
        assert "ahi" in result
        assert "respirate_rate" in result
        assert "ppg_config_0" in result
        assert all(pd.isna(result["ahi"]))
        assert all(pd.isna(result["respirate_rate"]))
        assert all(pd.isna(result["ppg_config_0"]))

        # Other columns are correctly converted / 他のカラムは正しく変換されている
        assert result["actI"] == input_data["acti"]
        assert result["T"] == input_data["temperature"]

    def test_convert_to_ml_feature_non_influx_missing_columns(self):
        """influx_db=False: No error even when some columns are missing / 一部カラムが欠けている場合もエラーにならない"""
        input_data = {
            "time": [1704067200, 1704067260, 1704067320],
            "hr": [70, 72, 75],
            "hrv": [50, 52, 55],
            "r": [100, 101, 102],
            "dc": [10, 11, 12],
            # "zc" is missing
            "steps": [100, 110, 120],
            "acti": [50, 51, 52],
            "temperature": [36.5, 36.6, 36.7],
            "sleep_f": [1, 1, 1],
            "wearing_f": [1, 1, 1],
            "chg": [0, 0, 0],
        }
        result = convert_to_ML_feature(input_data, influx_db=False)

        # Missing columns are filled with NaN / 欠けていたカラムがNaNで埋められている
        assert "zc" in result
        assert all(pd.isna(result["zc"]))

        # Other columns are correctly converted / 他のカラムは正しく変換されている
        assert result["time"] == input_data["time"]
        assert result["actI"] == input_data["acti"]
        assert result["T"] == input_data["temperature"]
        assert result["wearing"] == input_data["wearing_f"]