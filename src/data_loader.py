"""
Data loading utilities for the Store Sales Prediction System.

All functions in this module read directly from `data/raw/` without
modifying the original CSV files.
"""

from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import KAGGLE_FILES, RAW_DATA_DIR

# Mapping from short dataset keys to CSV filenames
DATASET_FILES: Dict[str, str] = {
    Path(filename).stem: filename for filename in KAGGLE_FILES
}

# Datasets that contain a 'date' column
DATE_COLUMN_DATASETS = {"train", "test", "oil", "holidays_events", "transactions"}


def load_csv(
    filename: str,
    data_dir: Path = RAW_DATA_DIR,
    parse_dates: bool = False,
) -> pd.DataFrame:
    """
    Load a single CSV file from `data_dir` into a Pandas DataFrame.

    Parameters
    ----------
    filename : str
        Name of the CSV file (e.g., 'train.csv').
    data_dir : Path, optional
        Directory containing the CSV file (defaults to RAW_DATA_DIR).
    parse_dates : bool, optional
        If True, automatically parse the 'date' column as datetime when present.
    """
    file_path = data_dir / filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"Expected dataset file not found: {file_path}. "
            "Make sure all 7 Kaggle CSV files are extracted into data/raw/."
        )

    stem = Path(filename).stem
    date_cols = ["date"] if (parse_dates and stem in DATE_COLUMN_DATASETS) else None
    return pd.read_csv(file_path, parse_dates=date_cols)


def load_all_datasets(
    data_dir: Path = RAW_DATA_DIR,
    parse_dates: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Load all seven Kaggle Store Sales CSV files into a dictionary of DataFrames.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary keyed by dataset name ('train', 'test', 'stores', 'oil',
        'holidays_events', 'transactions', 'sample_submission').
    """
    datasets: Dict[str, pd.DataFrame] = {}
    for name, filename in DATASET_FILES.items():
        datasets[name] = load_csv(
            filename=filename,
            data_dir=data_dir,
            parse_dates=parse_dates,
        )
    return datasets
