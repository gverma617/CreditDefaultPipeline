"""
transformer.py
--------------
Feature engineering for the Give Me Some Credit dataset.

New features created:
  1. TotalPastDueInstances  -- sum of all three past-due columns
  2. HasAnyPastDue          -- binary flag: any past due > 0
  3. log_MonthlyIncome      -- log1p transform (right-skewed distribution)
  4. log_RevolvingUtil      -- log1p transform (right-skewed distribution)
  5. CreditLinesPerAge      -- open credit lines relative to age
"""

import numpy as np
import pandas as pd


PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
TARGET = "SeriousDlqin2yrs"


class DataTransformer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def add_past_due_features(self) -> "DataTransformer":
        existing = [c for c in PAST_DUE_COLS if c in self.df.columns]
        self.df["TotalPastDueInstances"] = self.df[existing].sum(axis=1)
        self.df["HasAnyPastDue"] = (
            self.df["TotalPastDueInstances"] > 0
        ).astype(int)
        return self

    def add_log_transforms(self) -> "DataTransformer":
        self.df["log_MonthlyIncome"] = np.log1p(self.df["MonthlyIncome"])
        self.df["log_RevolvingUtil"] = np.log1p(
            self.df["RevolvingUtilizationOfUnsecuredLines"]
        )
        return self

    def add_credit_lines_per_age(self) -> "DataTransformer":
        self.df["CreditLinesPerAge"] = (
            self.df["NumberOfOpenCreditLinesAndLoans"] / self.df["age"]
        )
        return self

    def transform(self) -> pd.DataFrame:
        return (
            self.add_past_due_features()
                .add_log_transforms()
                .add_credit_lines_per_age()
                .df
        )
