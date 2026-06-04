"""Common utility functions"""

from typing import *

import numpy as np
import pandas as pd

from ..logger import logger


def convert_numpy_to_list(obj: Any) -> Any:
    """
    Recursively convert numpy arrays to lists in a dictionary.

    Args:
        obj (Any):
            Object to convert (can be array, dict, list, or primitive).

    Returns:
        Any:
            Object with numpy arrays converted to lists.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, dict):
        return {
            key: convert_numpy_to_list(value) for key, value in obj.items()
        }
    elif isinstance(obj, list):
        return [convert_numpy_to_list(item) for item in obj]
    else:
        return obj


def check_missing(df: pd.DataFrame) -> None:
    if df.isnull().sum().sum() > 0:
        null_cnt = df.isnull().sum()
        cols = null_cnt[null_cnt > 0].index.tolist()
        cnt = len(cols)
        msg = f"{cnt} columns have missing data: {cols}"
        logger.error(msg)
        raise ValueError(msg)


def merge_dicts(*args) -> Dict:
    return {k: v for d in args for k, v in d.items()}
