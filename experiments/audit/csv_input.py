"""Read archived decimal values consistently across supported pandas versions."""

from pathlib import Path

import pandas as pd


def read_numeric_csv(path: Path) -> pd.DataFrame:
    # Since pandas 3.1 all precision modes use the same converter.
    major, minor = map(int, pd.__version__.split(".")[:2])
    if (major, minor) < (3, 1):
        return pd.read_csv(path, float_precision="round_trip")
    return pd.read_csv(path)


def unique_index(frame: pd.DataFrame, keys, label: str) -> pd.DataFrame:
    indexed = frame.set_index(keys)
    if not indexed.index.is_unique:
        repeats = indexed.index[indexed.index.duplicated()].unique().tolist()[:3]
        raise ValueError(f"{label}: duplicate keys {repeats}")
    return indexed
