"""Tests for DataTransformer."""

import numpy as np
import pandas as pd
import pytest

from src.transformer import DataTransformer, PAST_DUE_COLS


def make_clean_df():
    return pd.DataFrame({
        "SeriousDlqin2yrs": [0, 1, 0, 1, 0],
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 0.9, 0.3, 0.0],
        "age": [25, 40, 55, 30, 50],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 2, 0, 1, 0],
        "DebtRatio": [0.2, 0.5, 0.3, 0.4, 0.1],
        "MonthlyIncome": [3000.0, 5000.0, 7000.0, 4000.0, 6000.0],
        "NumberOfOpenCreditLinesAndLoans": [5, 8, 10, 4, 6],
        "NumberOfTimes90DaysLate": [0, 1, 0, 0, 0],
        "NumberRealEstateLoansOrLines": [1, 2, 1, 0, 1],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 1, 0, 0],
        "NumberOfDependents": [0.0, 2.0, 1.0, 0.0, 3.0],
    })


def test_add_past_due_features_creates_total_column():
    assert "TotalPastDueInstances" in DataTransformer(make_clean_df()).add_past_due_features().df.columns


def test_add_past_due_features_creates_has_any_column():
    assert "HasAnyPastDue" in DataTransformer(make_clean_df()).add_past_due_features().df.columns


def test_total_past_due_is_sum_of_three_cols():
    df = make_clean_df()
    result = DataTransformer(df).add_past_due_features().df
    expected = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
    )
    pd.testing.assert_series_equal(
        result["TotalPastDueInstances"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_has_any_past_due_is_binary():
    result = DataTransformer(make_clean_df()).add_past_due_features().df
    assert set(result["HasAnyPastDue"].unique()).issubset({0, 1})


def test_has_any_past_due_is_zero_when_total_is_zero():
    df = make_clean_df()
    for col in PAST_DUE_COLS:
        df[col] = 0
    result = DataTransformer(df).add_past_due_features().df
    assert (result["HasAnyPastDue"] == 0).all()


def test_has_any_past_due_is_one_when_any_past_due():
    df = make_clean_df()
    df["NumberOfTime30-59DaysPastDueNotWorse"] = 3
    df["NumberOfTimes90DaysLate"] = 0
    df["NumberOfTime60-89DaysPastDueNotWorse"] = 0
    result = DataTransformer(df).add_past_due_features().df
    assert (result["HasAnyPastDue"] == 1).all()


def test_add_log_transforms_creates_log_monthly_income():
    assert "log_MonthlyIncome" in DataTransformer(make_clean_df()).add_log_transforms().df.columns


def test_add_log_transforms_creates_log_revolving_util():
    assert "log_RevolvingUtil" in DataTransformer(make_clean_df()).add_log_transforms().df.columns


def test_log_monthly_income_is_non_negative():
    result = DataTransformer(make_clean_df()).add_log_transforms().df
    assert (result["log_MonthlyIncome"] >= 0).all()


def test_log_monthly_income_equals_log1p():
    df = make_clean_df()
    result = DataTransformer(df).add_log_transforms().df
    expected = np.log1p(df["MonthlyIncome"])
    pd.testing.assert_series_equal(
        result["log_MonthlyIncome"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_log_revolving_util_equals_log1p():
    df = make_clean_df()
    result = DataTransformer(df).add_log_transforms().df
    expected = np.log1p(df["RevolvingUtilizationOfUnsecuredLines"])
    pd.testing.assert_series_equal(
        result["log_RevolvingUtil"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_add_credit_lines_per_age_creates_column():
    assert "CreditLinesPerAge" in DataTransformer(make_clean_df()).add_credit_lines_per_age().df.columns


def test_credit_lines_per_age_is_ratio():
    df = make_clean_df()
    result = DataTransformer(df).add_credit_lines_per_age().df
    expected = df["NumberOfOpenCreditLinesAndLoans"] / df["age"]
    pd.testing.assert_series_equal(
        result["CreditLinesPerAge"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )


def test_credit_lines_per_age_is_positive():
    result = DataTransformer(make_clean_df()).add_credit_lines_per_age().df
    assert (result["CreditLinesPerAge"] > 0).all()


def test_transform_returns_dataframe():
    assert isinstance(DataTransformer(make_clean_df()).transform(), pd.DataFrame)


def test_transform_adds_all_five_features():
    result = DataTransformer(make_clean_df()).transform()
    for col in ["TotalPastDueInstances", "HasAnyPastDue",
                "log_MonthlyIncome", "log_RevolvingUtil", "CreditLinesPerAge"]:
        assert col in result.columns, f"Missing column: {col}"


def test_transform_preserves_original_columns():
    df = make_clean_df()
    result = DataTransformer(df).transform()
    for col in df.columns:
        assert col in result.columns
