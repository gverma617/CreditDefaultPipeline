"""Tests for DataValidator."""

import pandas as pd
import pytest

from src.validator import DataValidator, RAW_REQUIRED, CLEAN_NO_NULL, TRANSFORMED_REQUIRED


def make_raw_df():
    return pd.DataFrame({
        "SeriousDlqin2yrs": [0, 1, 0],
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 0.9],
        "age": [25, 40, 55],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 0, 1],
        "DebtRatio": [0.2, 0.5, 0.3],
        "MonthlyIncome": [3000.0, None, 7000.0],
        "NumberOfOpenCreditLinesAndLoans": [5, 8, 10],
        "NumberOfTimes90DaysLate": [0, 0, 0],
        "NumberRealEstateLoansOrLines": [1, 2, 1],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 0],
        "NumberOfDependents": [0.0, None, 1.0],
    })


def make_clean_df():
    return pd.DataFrame({
        "SeriousDlqin2yrs": [0, 1, 0],
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 0.9],
        "age": [25, 40, 55],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 0, 1],
        "DebtRatio": [0.2, 0.5, 0.3],
        "MonthlyIncome": [3000.0, 5000.0, 7000.0],
        "NumberOfOpenCreditLinesAndLoans": [5, 8, 10],
        "NumberOfTimes90DaysLate": [0, 0, 0],
        "NumberRealEstateLoansOrLines": [1, 2, 1],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 0],
        "NumberOfDependents": [0.0, 0.0, 1.0],
    })


def make_transformed_df():
    df = make_clean_df().copy()
    df["TotalPastDueInstances"] = [0, 0, 1]
    df["HasAnyPastDue"] = [0, 0, 1]
    df["log_MonthlyIncome"] = [8.006, 8.517, 8.854]
    df["log_RevolvingUtil"] = [0.095, 0.405, 0.642]
    df["CreditLinesPerAge"] = df["NumberOfOpenCreditLinesAndLoans"] / df["age"]
    return df


def test_empty_dataframe_raises():
    with pytest.raises(ValueError, match="empty"):
        DataValidator(pd.DataFrame()).check_no_empty_dataframe()


def test_non_empty_dataframe_does_not_raise():
    DataValidator(make_raw_df()).check_no_empty_dataframe()


def test_required_columns_present_does_not_raise():
    DataValidator(make_raw_df()).check_required_columns(RAW_REQUIRED)


def test_missing_required_column_raises():
    df = make_raw_df().drop(columns=["age"])
    with pytest.raises(ValueError, match="Missing required columns"):
        DataValidator(df).check_required_columns(RAW_REQUIRED)


def test_missing_multiple_columns_raises():
    df = make_raw_df().drop(columns=["age", "DebtRatio"])
    with pytest.raises(ValueError, match="Missing required columns"):
        DataValidator(df).check_required_columns(RAW_REQUIRED)


def test_check_no_nulls_passes_when_no_nulls():
    DataValidator(make_clean_df()).check_no_nulls(["MonthlyIncome", "NumberOfDependents"])


def test_check_no_nulls_raises_when_null_present():
    with pytest.raises(ValueError, match="null"):
        DataValidator(make_raw_df()).check_no_nulls(["MonthlyIncome"])


def test_check_no_nulls_skips_missing_column():
    DataValidator(make_clean_df()).check_no_nulls(["NonExistentColumn"])


def test_target_binary_passes_for_zero_and_one():
    DataValidator(make_raw_df()).check_target_binary()


def test_target_binary_raises_for_non_binary():
    df = make_raw_df().copy()
    df["SeriousDlqin2yrs"] = [0, 1, 2]
    with pytest.raises(ValueError, match="binary"):
        DataValidator(df).check_target_binary()


def test_target_binary_skips_if_column_missing():
    DataValidator(make_clean_df().drop(columns=["SeriousDlqin2yrs"])).check_target_binary()


def test_check_column_range_passes_within_range():
    DataValidator(make_clean_df()).check_column_range("age", 0, 120)


def test_check_column_range_raises_below_min():
    df = make_clean_df().copy()
    df["age"] = [10, 40, 55]
    with pytest.raises(ValueError, match="out of range"):
        DataValidator(df).check_column_range("age", 18, 100)


def test_check_column_range_raises_above_max():
    df = make_clean_df().copy()
    df["age"] = [25, 40, 200]
    with pytest.raises(ValueError, match="out of range"):
        DataValidator(df).check_column_range("age", 18, 100)


def test_check_column_range_skips_missing_column():
    DataValidator(make_clean_df()).check_column_range("NonExistent", 0, 100)


def test_check_age_valid_passes_for_valid_ages():
    DataValidator(make_clean_df()).check_age_valid()


def test_check_age_valid_raises_for_underage():
    df = make_clean_df().copy()
    df["age"] = [15, 40, 55]
    with pytest.raises(ValueError, match="age"):
        DataValidator(df).check_age_valid()


def test_check_age_valid_raises_for_over_100():
    df = make_clean_df().copy()
    df["age"] = [25, 40, 105]
    with pytest.raises(ValueError, match="age"):
        DataValidator(df).check_age_valid()


def test_validate_raw_passes_for_valid_data():
    DataValidator(make_raw_df()).validate_raw()


def test_validate_raw_raises_for_empty():
    with pytest.raises(ValueError):
        DataValidator(pd.DataFrame()).validate_raw()


def test_validate_raw_raises_for_missing_column():
    with pytest.raises(ValueError):
        DataValidator(make_raw_df().drop(columns=["SeriousDlqin2yrs"])).validate_raw()


def test_validate_clean_passes_for_clean_data():
    DataValidator(make_clean_df()).validate_clean()


def test_validate_clean_raises_for_null_in_income():
    df = make_clean_df().copy()
    df.loc[0, "MonthlyIncome"] = None
    with pytest.raises(ValueError):
        DataValidator(df).validate_clean()


def test_validate_clean_raises_for_invalid_age():
    df = make_clean_df().copy()
    df.loc[0, "age"] = 15
    with pytest.raises(ValueError):
        DataValidator(df).validate_clean()


def test_validate_clean_raises_for_util_above_one():
    df = make_clean_df().copy()
    df.loc[0, "RevolvingUtilizationOfUnsecuredLines"] = 2.0
    with pytest.raises(ValueError):
        DataValidator(df).validate_clean()


def test_validate_transformed_passes_for_full_data():
    DataValidator(make_transformed_df()).validate_transformed()


def test_validate_transformed_raises_for_missing_feature():
    with pytest.raises(ValueError, match="Missing required columns"):
        DataValidator(make_transformed_df().drop(columns=["TotalPastDueInstances"])).validate_transformed()


def test_validate_transformed_raises_for_null_in_feature():
    df = make_transformed_df().copy()
    df.loc[0, "log_MonthlyIncome"] = None
    with pytest.raises(ValueError, match="null"):
        DataValidator(df).validate_transformed()
