"""
ingestor.py
-----------
Loads the Give Me Some Credit CSV dataset.
Drops the anonymous row-index column and returns a clean DataFrame.
"""

import pandas as pd
from pathlib import Path


class DataIngestor:
    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
    DROP_COLUMNS = ["Unnamed: 0"]

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def validate_file(self) -> None:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        if self.file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {self.file_path.suffix}. "
                f"Expected one of {self.SUPPORTED_EXTENSIONS}"
            )

    def load(self) -> pd.DataFrame:
        self.validate_file()
        if self.file_path.suffix.lower() == ".csv":
            df = pd.read_csv(self.file_path)
        else:
            df = pd.read_excel(self.file_path)

        if df.empty:
            raise ValueError(f"Loaded file is empty: {self.file_path}")

        cols_to_drop = [c for c in self.DROP_COLUMNS if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        return df
