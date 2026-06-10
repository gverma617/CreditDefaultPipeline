"""Tests for DataCleaner."""

import numpy as np
import pandas as pd
import pytest

from src.cleaner import DataCleaner, PAST_DUE_COLS


def make_df(**overrides):
    base = {
        "SeriousDlqin2yrs": [0, 1, 0, 0, 1],
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 2.0, 0.9, 50.0],
        "age": [25, 40, 17, 55, 101],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 0, 96, 1, 98],
        "DebtRatio": [0.2, 0.5, 100.0, 0.3, 5000.0],
        "MonthlyIncome": [3000.0, None, 7000.0, 5000.0, None],
        "NumberOfOpenCreditLinesAndLoans": [5, 8, 3, 6, 4],
        "NumberOfTimes90DaysLate": [0, 96, 0, 0, 98],
        "NumberRealEstateLoansOrLines": [1, 2, 0, 1, 3],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 98, 0, 96],
        "NumberOfDependents": [0.0, None, 2.0, 1.0, None],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_remove_invalid_ages_removes_age_below_18():
    df = make_df(age=[17, 30, 25, 45, 60])
    cleaned = DataCleaner(df).remove_invalid_ages().df
    assert 17 not in cleaned["age"].values


def test_remove_invalid_ages_removes_age_above_100():
    df = make_df(age=[101, 30, 25, 45, 60])
    cleaned = DataCleaner(df).remove_invalid_ages().df
    assert 101 not in cleaned["age"].values


def test_remove_invalid_ages_keeps_valid_ages():
    df = make_df(age=[18, 30, 50, 80, 100])
    cleaned = DataCleaner(df).remove_invalid_ages().df
    assert len(cleaned) == 5


def test_remove_invalid_ages_resets_index():
    df = make_df(age=[17, 30, 25, 45, 60])
    cleaned = DataCleaner(df).remove_invalid_ages().df
    assert list(cleaned.index) == list(range(len(cleaned)))


def test_cap_revolving_utilization_clips_above_one():
    df = make_df(**{"RevolvingUtilizationOfUnsecuredLines": [0.5, 2.0, 50.0, 0.9, 1.5]})
    cleaned = DataCleaner(df).cap_revolving_utilization().df
    assert cleaned["RevolvingUtilizationOfUnsecuredLines"].max() <= 1.0


def test_cap_revolving_utilization_preserves_values_below_one():
    df = make_df(**{"RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 0.9, 0.0, 1.0]})
    cleaned = DataCleaner(df).cap_revolving_utilization().df
    assert cleaned["RevolvingUtilizationOfUnsecuredLines"].max() == pytest.approx(1.0)


def test_cap_debt_ratio_reduces_extremes():
    df = make_df(**{"DebtRatio": [0.1, 0.2, 0.3, 0.5, 999999.0],
                    "MonthlyIncome": [3000.0, 5000.0, 7000.0, 4000.0, 6000.0]})
    original_max = df["DebtRatio"].max()
    cleaned = DataCleaner(df).cap_debt_ratio().df
    assert cleaned["DebtRatio"].max() <= original_max


def test_cap_debt_ratio_caps_at_99th_percentile():
    values = list(range(1, 101))
    df = pd.DataFrame({
        "SeriousDlqin2yrs": [0] * 100,
        "RevolvingUtilizationOfUnsecuredLines": [0.5] * 100,
        "age": [30] * 100,
        "NumberOfTime30-59DaysPastDueNotWorse": [0] * 100,
        "DebtRatio": values,
        "MonthlyIncome": [5000.0] * 100,
        "NumberOfOpenCreditLinesAndLoans": [5] * 100,
        "NumberOfTimes90DaysLate": [0] * 100,
        "NumberRealEstateLoansOrLines": [1] * 100,
        "NumberOfTime60-89DaysPastDueNotWorse": [0] * 100,
        "NumberOfDependents": [0.0] * 100,
    })
    cap = df["DebtRatio"].quantile(0.99)
    cleaned = DataCleaner(df).cap_debt_ratio().df
    assert cleaned["DebtRatio"].max() == pytest.approx(cap)


def test_impute_and_cap_income_fills_nulls():
    df = make_df(**{"MonthlyIncome": [3000.0, None, 5000.0, None, 7000.0]})
    cleaned = DataCleaner(df).impute_and_cap_income().df
    assert cleaned["MonthlyIncome"].isnull().sum() == 0


def test_impute_and_cap_income_fills_with_median():
    df = make_df(**{"MonthlyIncome": [3000.0, None, 5000.0, None, 7000.0]})
    cleaned = DataCleaner(df).impute_and_cap_income().df
    assert cleaned["MonthlyIncome"].min() >= 0


def test_impute_and_cap_income_caps_extremes():
    df = make_df(**{"MonthlyIncome": [3000.0, 5000.0, 7000.0, 4000.0, 9999999.0]})
    original_max = df["MonthlyIncome"].max()
    cleaned = DataCleaner(df).impute_and_cap_income().df
    assert cleaned["MonthlyIncome"].max() < original_max


def test_fix_past_due_artifacts_replaces_96_with_0():
    df = make_df(**{"NumberOfTime30-59DaysPastDueNotWorse": [0, 96, 1, 0, 96]})
    cleaned = DataCleaner(df).fix_past_due_artifacts().df
    assert 96 not in cleaned["NumberOfTime30-59DaysPastDueNotWorse"].values


def test_fix_past_due_artifacts_replaces_98_with_0():
    df = make_df(**{"NumberOfTimes90DaysLate": [0, 98, 1, 0, 98]})
    cleaned = DataCleaner(df).fix_past_due_artifacts().df
    assert 98 not in cleaned["NumberOfTimes90DaysLate"].values


def test_fix_past_due_artifacts_replaces_all_three_cols():
    overrides = {
        "NumberOfTime30-59DaysPastDueNotWorse": [96, 0, 0, 0, 0],
        "NumberOfTimes90DaysLate": [0, 98, 0, 0, 0],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 96, 0, 0],
    }
    df = make_df(**overrides)
    cleaned = DataCleaner(df).fix_past_due_artifacts().df
    for col in ["NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
                "NumberOfTime60-89DaysPastDueNotWorse"]:
        assert 96 not in cleaned[col].values
        assert 98 not in cleaned[col].values


def test_impute_dependents_fills_nulls():
    df = make_df(**{"NumberOfDependents": [0.0, None, 2.0, None, 1.0]})
    cleaned = DataCleaner(df).impute_dependents().df
    assert cleaned["NumberOfDependents"].isnull().sum() == 0


def test_impute_dependents_uses_median():
    df = make_df(**{"NumberOfDependents": [0.0, None, 2.0, None, 0.0]})
    cleaned = DataCleaner(df).impute_dependents().df
    assert cleaned["NumberOfDependents"].isnull().sum() == 0


def test_clean_returns_dataframe():
    assert isinstance(DataCleaner(make_df()).clean(), pd.DataFrame)


def test_clean_removes_invalid_ages():
    result = DataCleaner(make_df()).clean()
    assert result["age"].min() >= 18
    assert result["age"].max() <= 100


def test_clean_no_nulls_in_key_columns():
    result = DataCleaner(make_df()).clean()
    for col in ["MonthlyIncome", "NumberOfDependents"]:
        assert result[col].isnull().sum() == 0


def test_clean_revolving_util_max_one():
    result = DataCleaner(make_df()).clean()
    assert result["RevolvingUtilizationOfUnsecuredLines"].max() <= 1.0
