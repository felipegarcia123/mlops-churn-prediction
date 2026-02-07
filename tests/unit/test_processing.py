"""Unit tests for data processing."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.config import DataProcessingConfig, get_processing_config
from churn_prediction.data.processing import build_preprocessor, clean_data, split_data
from churn_prediction.data.validation import validate_quality, validate_schema


class TestValidation:
    def test_validate_schema_passes(self, raw_telco_df: pd.DataFrame) -> None:
        assert validate_schema(raw_telco_df) is True

    def test_validate_schema_fails_missing_column(self, raw_telco_df: pd.DataFrame) -> None:
        df = raw_telco_df.drop(columns=["Churn"])
        assert validate_schema(df) is False

    def test_validate_quality_report(self, raw_telco_df: pd.DataFrame) -> None:
        report = validate_quality(raw_telco_df)
        assert "total_rows" in report
        assert report["total_rows"] == len(raw_telco_df)
        assert "duplicates" in report
        assert "null_counts" in report


class TestCleaning:
    def test_clean_data_encodes_target(self, raw_telco_df: pd.DataFrame) -> None:
        config = get_processing_config()
        cleaned = clean_data(raw_telco_df, config)
        assert cleaned["Churn"].dtype in [np.int64, np.int32, int]
        assert set(cleaned["Churn"].unique()).issubset({0, 1})

    def test_clean_data_drops_customer_id(self, raw_telco_df: pd.DataFrame) -> None:
        config = get_processing_config()
        cleaned = clean_data(raw_telco_df, config)
        assert "customerID" not in cleaned.columns

    def test_clean_data_converts_total_charges(self, raw_telco_df: pd.DataFrame) -> None:
        config = get_processing_config()
        cleaned = clean_data(raw_telco_df, config)
        assert cleaned["TotalCharges"].dtype == np.float64
        assert not cleaned["TotalCharges"].isnull().any()

    def test_clean_data_encodes_binary_features(self, raw_telco_df: pd.DataFrame) -> None:
        config = get_processing_config()
        cleaned = clean_data(raw_telco_df, config)
        # gender should be encoded to 0/1
        assert cleaned["gender"].isin([0, 1]).all()


class TestSplit:
    def test_split_preserves_size(self, cleaned_df: pd.DataFrame) -> None:
        config = get_processing_config()
        X_train, X_test, y_train, y_test = split_data(cleaned_df, config)
        assert len(X_train) + len(X_test) == len(cleaned_df)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_split_stratified(self, cleaned_df: pd.DataFrame) -> None:
        config = get_processing_config()
        X_train, X_test, y_train, y_test = split_data(cleaned_df, config)
        # Churn rate should be similar in train and test
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - test_rate) < 0.05

    def test_split_no_target_leak(self, cleaned_df: pd.DataFrame) -> None:
        config = get_processing_config()
        X_train, X_test, y_train, y_test = split_data(cleaned_df, config)
        assert config.target_column not in X_train.columns
        assert config.target_column not in X_test.columns


class TestPreprocessor:
    def test_build_preprocessor(self) -> None:
        config = get_processing_config()
        preprocessor = build_preprocessor(config)
        assert preprocessor is not None
        assert len(preprocessor.transformers) == 2  # num + cat
