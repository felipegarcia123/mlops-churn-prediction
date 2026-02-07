"""Unit tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.features.engineering import add_engineered_features


class TestFeatureEngineering:
    def test_adds_charge_per_month(self, cleaned_df: pd.DataFrame) -> None:
        result = add_engineered_features(cleaned_df)
        assert "charge_per_month" in result.columns
        # For tenure > 0, charge_per_month = TotalCharges / tenure
        mask = result["tenure"] > 0
        expected = result.loc[mask, "TotalCharges"] / result.loc[mask, "tenure"]
        np.testing.assert_array_almost_equal(
            result.loc[mask, "charge_per_month"].values,
            expected.values,
        )

    def test_adds_tenure_group(self, cleaned_df: pd.DataFrame) -> None:
        result = add_engineered_features(cleaned_df)
        assert "tenure_group" in result.columns
        valid_groups = {"0-12", "13-24", "25-48", "49-72", "73+"}
        actual_groups = set(result["tenure_group"].dropna().unique())
        assert actual_groups.issubset(valid_groups)

    def test_adds_num_services(self, cleaned_df: pd.DataFrame) -> None:
        result = add_engineered_features(cleaned_df)
        assert "num_services" in result.columns
        assert result["num_services"].min() >= 0
        assert result["num_services"].max() <= 7  # Max 7 service columns

    def test_adds_charge_ratio(self, cleaned_df: pd.DataFrame) -> None:
        result = add_engineered_features(cleaned_df)
        assert "charge_ratio" in result.columns
        # charge_ratio should be non-negative
        assert (result["charge_ratio"] >= 0).all()

    def test_does_not_modify_original(self, cleaned_df: pd.DataFrame) -> None:
        original_cols = set(cleaned_df.columns)
        _ = add_engineered_features(cleaned_df)
        assert set(cleaned_df.columns) == original_cols

    def test_handles_zero_tenure(self) -> None:
        """For customers with tenure=0, charge_per_month should equal MonthlyCharges."""
        df = pd.DataFrame({
            "tenure": [0],
            "MonthlyCharges": [50.0],
            "TotalCharges": [0.0],
            "PhoneService": [1],
        })
        result = add_engineered_features(df)
        assert result["charge_per_month"].iloc[0] == 50.0
