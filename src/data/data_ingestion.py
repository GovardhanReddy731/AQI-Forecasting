"""
Data Ingestion Module.

Loads raw Bengaluru CAAQMS station datasets, validates formats,
and prepares raw DataFrames for downstream preprocessing.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
from src.utils.logging_utils import logger


class DataIngestion:
    """Handles loading and initial schema normalization of raw monitoring data."""

    def __init__(self, raw_data_dir: str = "data/raw/"):
        self.raw_data_dir = Path(raw_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    def load_station_csv(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Loads a single station CSV file, attempts to parse DateTimeIndex,
        and standardizes initial structure.

        Args:
            file_path: Path to raw CSV file.

        Returns:
            pd.DataFrame with DatetimeIndex.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw data file not found: {file_path}")

        logger.info(f"Ingesting raw station data from: {path.name}")
        df = pd.read_csv(path)

        # Detect and set DatetimeIndex
        date_candidates = [
            "datetime",
            "timestamp",
            "date",
            "from_date",
            "to_date",
            "Date",
            "Timestamp",
            "From Date",
            "To Date",
        ]
        date_col = None
        for c in date_candidates:
            if c in df.columns:
                date_col = c
                break

        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.set_index(date_col)
            logger.info(f"Successfully set DatetimeIndex using column '{date_col}'")
        else:
            logger.warning(
                "No standard datetime column found during initial parse; index retained."
            )

        return df

    def scan_raw_stations(self) -> Dict[str, pd.DataFrame]:
        """
        Scans the raw data directory for all available CSV station files.

        Returns:
            Dictionary mapping station filename (without extension) to its DataFrame.
        """
        station_files = list(self.raw_data_dir.glob("*.csv"))
        datasets = {}

        for p in station_files:
            station_id = p.stem
            try:
                df = self.load_station_csv(p)
                if isinstance(df.index, pd.DatetimeIndex) and len(df) > 0:
                    datasets[station_id] = df
            except Exception as e:
                logger.error(f"Failed to load raw station file {p.name}: {e}")

        logger.info(f"Loaded {len(datasets)} valid station datasets from {self.raw_data_dir}")
        return datasets
