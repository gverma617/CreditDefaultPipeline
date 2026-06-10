"""Tests for DataIngestor."""

import pandas as pd
import pytest

from src.ingestor import DataIngestor


@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame({
        "Unnamed: 0": [1, 2, 3],
        "SeriousDlqin2yrs": [0, 1, 0],
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.5, 0.9],
        "age": [25, 40, 55],
        "MonthlyIncome": [3000.0, 5000.0, 7000.0],
    })
    path = tmp_path / "test_data.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def csv_without_unnamed(tmp_path):
    df = pd.DataFrame({"SeriousDlqin2yrs": [0, 1], "age": [30, 45]})
    path = tmp_path / "clean.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_file_not_found_raises():
    with pytest.raises(FileNotFoundError):
        DataIngestor("/nonexistent/path/data.csv").validate_file()


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported file type"):
        DataIngestor(str(path)).validate_file()


def test_supported_csv_extension_does_not_raise(sample_csv):
    DataIngestor(sample_csv).validate_file()


def test_load_returns_dataframe(sample_csv):
    df = DataIngestor(sample_csv).load()
    assert isinstance(df, pd.DataFrame)


def test_load_drops_unnamed_column(sample_csv):
    df = DataIngestor(sample_csv).load()
    assert "Unnamed: 0" not in df.columns


def test_load_keeps_data_columns(sample_csv):
    df = DataIngestor(sample_csv).load()
    assert "SeriousDlqin2yrs" in df.columns
    assert "age" in df.columns


def test_load_returns_correct_row_count(sample_csv):
    df = DataIngestor(sample_csv).load()
    assert len(df) == 3


def test_load_csv_without_unnamed_still_works(csv_without_unnamed):
    df = DataIngestor(csv_without_unnamed).load()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2


def test_load_empty_csv_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(Exception):
        DataIngestor(str(path)).load()
