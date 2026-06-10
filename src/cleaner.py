"""
cleaner.py
----------
Cleans the Give Me Some Credit dataset.

Issues handled:
  1. Invalid ages (< 18 or > 100) -- rows removed
  2. RevolvingUtilization outliers (> 1.0) -- capped at 1.0
  3. DebtRatio outliers -- capped at 99th percentile
  4. MonthlyIncome missing (29 k rows) -- median imputation
  5. MonthlyIncome extreme outliers -- capped at 99th percentile
  6. Past-due coding artifacts (96 / 98 values) -- replaced with 0
  7. NumberOfDependents missing (3.9 k rows) -- median imputation
"""

import numpy as np
import pandas as pd


PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
ARTIFACT_VALUES = {96, 98}

INCOME_COL = "MonthlyIncome"
UTIL_COL = "RevolvingUtilizationOfUnsecuredLines"
DEBT_COL = "DebtRatio"
DEPS_COL = "NumberOfDependents"
AGE_COL = "age"


class DataCleaner:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def remove_invalid_ages(self) -> "DataCleaner":
        before = len(self.df)
        self.df = self.df[(self.df[AGE_COL] >= 18) & (self.df[AGE_COL] <= 100)]
        removed = before - len(self.df)
        if removed:
            self.df = self.df.reset_index(drop=True)
        return self

    def cap_revolving_utilization(self) -> "DataCleaner":
        self.df[UTIL_COL] = self.df[UTIL_COL].clip(upper=1.0)
        return self

    def cap_debt_ratio(self) -> "DataCleaner":
        cap = self.df[DEBT_COL].quantile(0.99)
        self.df[DEBT_COL] = self.df[DEBT_COL].clip(upper=cap)
        return self

    def impute_and_cap_income(self) -> "DataCleaner":
        median_income = self.df[INCOME_COL].median()
        self.df[INCOME_COL] = self.df[INCOME_COL].fillna(median_income)
        cap = self.df[INCOME_COL].quantile(0.99)
        self.df[INCOME_COL] = self.df[INCOME_COL].clip(upper=cap)
        return self

    def fix_past_due_artifacts(self) -> "DataCleaner":
        for col in PAST_DUE_COLS:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(
                    {v: 0 for v in ARTIFACT_VALUES}
                )
        return self

    def impute_dependents(self) -> "DataCleaner":
        median_deps = self.df[DEPS_COL].median()
        self.df[DEPS_COL] = self.df[DEPS_COL].fillna(median_deps)
        return self

    def clean(self) -> pd.DataFrame:
        return (
            self.remove_invalid_ages()
                .cap_revolving_utilization()
                .cap_debt_ratio()
                .impute_and_cap_income()
                .fix_past_due_artifacts()
                .impute_dependents()
                .df
        )
