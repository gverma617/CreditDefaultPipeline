"""
pipeline.py
-----------
Orchestrates the full data processing pipeline.
"""

import pandas as pd
from src.ingestor import DataIngestor
from src.cleaner import DataCleaner
from src.transformer import DataTransformer
from src.validator import DataValidator

TARGET = "SeriousDlqin2yrs"


class CreditDefaultPipeline:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def run(self):
        # [1/5] Ingest
        print("[1/5] Ingesting data...", end="  ")
        df = DataIngestor(self.file_path).load()
        print(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")

        # [2/5] Validate raw
        print("[2/5] Validating raw data...", end="  ")
        DataValidator(df).validate_raw()
        print("Raw data passed validation.")

        # [3/5] Clean + validate
        print("[3/5] Cleaning data...", end="  ")
        df = DataCleaner(df).clean()
        DataValidator(df).validate_clean()
        print(f"Cleaned. {len(df):,} rows remain.")

        # [4/5] Transform + validate
        print("[4/5] Engineering features...", end="  ")
        df = DataTransformer(df).transform()
        DataValidator(df).validate_transformed()
        print(f"Transformation complete. {len(df.columns)} features.")

        # [5/5] Split
        print("[5/5] Separating features and target...", end="  ")
        y = df[TARGET]
        X = df.drop(columns=[TARGET])
        counts = y.value_counts().to_dict()
        print(f"Features: {len(X.columns)} | Target: {counts}")

        print("Pipeline complete.")
        return X, y
