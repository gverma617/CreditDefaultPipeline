"""
validator.py
------------
Data quality checks at each pipeline stage.
"""

from typing import List
import pandas as pd


RAW_REQUIRED = [
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

CLEAN_NO_NULL = ["MonthlyIncome", "NumberOfDependents", "SeriousDlqin2yrs"]

TRANSFORMED_REQUIRED = [
    "TotalPastDueInstances",
    "HasAnyPastDue",
    "log_MonthlyIncome",
    "log_RevolvingUtil",
    "CreditLinesPerAge",
]


class DataValidator:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def check_no_empty_dataframe(self) -> None:
        if self.df.empty:
            raise ValueError("DataFrame is empty.")

    def check_required_columns(self, required: List[str]) -> None:
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def check_no_nulls(self, columns: List[str]) -> None:
        for col in columns:
            if col not in self.df.columns:
                continue
            if self.df[col].isnull().any():
                raise ValueError(
                    f"Column '{col}' contains null values after cleaning."
                )

    def check_target_binary(self, target: str = "SeriousDlqin2yrs") -> None:
        if target not in self.df.columns:
            return
        unique = set(self.df[target].dropna().unique())
        if not unique.issubset({0, 1}):
            raise ValueError(
                f"Target column '{target}' must be binary (0/1). "
                f"Found: {unique}"
            )

    def check_column_range(self, col: str, min_val: float, max_val: float) -> None:
        if col not in self.df.columns:
            return
        actual_min = self.df[col].min()
        actual_max = self.df[col].max()
        if actual_min < min_val or actual_max > max_val:
            raise ValueError(
                f"Column '{col}' out of range [{min_val}, {max_val}]. "
                f"Actual: [{actual_min}, {actual_max}]"
            )

    def check_age_valid(self) -> None:
        if "age" not in self.df.columns:
            return
        if (self.df["age"] < 18).any() or (self.df["age"] > 100).any():
            raise ValueError("Column 'age' contains values outside [18, 100].")

    def validate_raw(self) -> None:
        self.check_no_empty_dataframe()
        self.check_required_columns(RAW_REQUIRED)
        self.check_target_binary()

    def validate_clean(self) -> None:
        self.check_no_empty_dataframe()
        self.check_no_nulls(CLEAN_NO_NULL)
        self.check_age_valid()
        self.check_column_range("RevolvingUtilizationOfUnsecuredLines", 0.0, 1.0)

    def validate_transformed(self) -> None:
        self.check_no_empty_dataframe()
        self.check_required_columns(TRANSFORMED_REQUIRED)
        self.check_no_nulls(TRANSFORMED_REQUIRED)
