"""Utility functions for file I/O and data conversion."""

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Union

import numpy as np
import pandas as pd
import yaml

from ..logger import logger


def save_json(path: Path, data: Dict, verbose: bool = False) -> None:
    """
    Writes a dictionary to a JSON file.

    Args:
        path (Path):
            Path to the JSON file to write.
        data (Dict):
            The dictionary data to write to the file.
        verbose (bool):
            Whether to log informational messages.

    Returns:
        None:
            This function doesn't return anything.

    Raises:
        ValueError:
            If the file extension is not '.json'.
        FileNotFoundError:
            If the directory does not exist.
        Exception:
            If an unexpected error occurs during the write operation.
    """
    if path.suffix != ".json":
        msg = f"The file {path} does not have a .json extension"
        logger.error(msg)
        raise ValueError(msg)

    try:
        # Ensure the directory exists
        if not path.parent.exists():
            msg = f"Directory {path.parent} does not exist"
            logger.error(msg)
            raise FileNotFoundError(msg)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

        if verbose:
            logger.info(f"JSON file {path} has been saved")
    except FileNotFoundError as e:
        msg = f"File {path} not found"
        logger.error(f"{msg}: {e}")
        raise FileNotFoundError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while writing JSON file {path}"
        logger.error(f"{msg}: {e}")
        raise Exception(msg) from e


def read_json(
    path,
    verbose: bool = False,
    keys_to_integer: bool = False,
) -> Dict:
    """
    Reads a JSON file and returns a dict.

    Args:
        path:
            Path to the JSON file (Path or importlib.resources path).
        verbose (bool):
            Whether to do any info logs.
        keys_to_integer (bool):
            Whether to convert string keys to integers.

    Returns:
        Dict:
            The JSON content as a dict.

    Raises:
        ValueError:
            If the file is not a JSON file.
        FileNotFoundError:
            If the file is not found.
        json.JSONDecodeError:
            If there is an error parsing the JSON file.
    """
    path_str = str(path)
    if not path_str.endswith(".json"):
        msg = f"The file {path} is not a JSON file"
        logger.error(msg)
        raise ValueError(msg)

    try:
        if hasattr(path, "read_text") and not isinstance(path, Path):
            # importlib.resources path object
            content_text = path.read_text()
            content = json.loads(content_text)
        else:
            # Regular Path object
            with open(path, "r") as file:
                content = json.load(file)

        if verbose:
            logger.info(f"JSON file {path} has been loaded")
        if keys_to_integer:
            content = {int(k): v for k, v in content.items()}
        return content
    except FileNotFoundError as e:
        msg = f"File {path} not found"
        logger.error(f"{msg}: {e}")
        raise FileNotFoundError(msg) from e
    except json.JSONDecodeError as e:
        msg = f"Error parsing JSON file {path}"
        logger.error(f"{msg}: {e}")
        raise json.JSONDecodeError(msg) from e
    except ValueError:
        msg = "Could not convert non-integer keys to integers in JSON file"
        logger.error(msg)
        raise ValueError(msg)
    except Exception as e:
        msg = f"An unexpected error occurred while reading JSON file {path}"
        logger.error(f"{msg}: {e}")
        raise Exception(msg) from e


def read_yaml(path, verbose: bool = False) -> Dict[Any, Any]:
    """
    Reads a yaml file, and returns a dict.

    Args:
        path:
            Path to the yaml file (Path, str, or importlib.resources path).
        verbose (bool):
            Whether to do any info logs.

    Returns:
        Dict[Any, Any]:
            The yaml content as a dict.

    Raises:
        ValueError:
            If the file is not a YAML file.
        FileNotFoundError:
            If the file is not found.
        yaml.YAMLError:
            If there is an error parsing the yaml file.
    """

    if isinstance(path, str):
        path = Path(path)

    path_str = str(path)
    if not any(path_str.endswith(ext) for ext in [".yaml", ".yml"]):
        msg = f"The file {path} is not a YAML file"
        logger.error(msg)
        raise ValueError(msg)

    try:
        if hasattr(path, "read_text") and not isinstance(path, Path):
            # importlib.resources path object
            content_text = path.read_text()
            content = yaml.safe_load(content_text)
        else:
            # Regular Path object
            with open(path, "r") as file:
                content = yaml.safe_load(file)

        if verbose:
            logger.info(f"YAML file {path} has been loaded")
        return content
    except FileNotFoundError as e:
        msg = f"File {path} not found"
        logger.error(f"{msg}: {e}")
        raise FileNotFoundError(msg) from e
    except yaml.YAMLError as e:
        msg = f"Error parsing YAML file {path}"
        logger.error(f"{msg}: {e}")
        raise yaml.YAMLError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while reading YAML file {path}"
        logger.error(f"{msg}: {e}")
        raise Exception(msg) from e


def save_pkl(path: Path, data: Any, verbose: bool = False) -> None:
    """
    Writes data to a pickle file.

    Args:
        path (Path):
            Path to the pickle file to write.
        data (Any):
            The data to write to the file.
        verbose (bool):
            Whether to log informational messages.

    Returns:
        None:
            This function doesn't return anything.

    Raises:
        ValueError:
            If the file extension is not '.pkl' or '.pickle'.
        FileNotFoundError:
            If the directory does not exist.
        Exception:
            If an unexpected error occurs during the write operation.
    """
    if path.suffix not in [".pkl", ".pickle"]:
        msg = f"The file {path} does not have a .pkl or .pickle extension"
        logger.error(msg)
        raise ValueError(msg)

    try:
        # Ensure the directory exists
        if not path.parent.exists():
            msg = f"Directory {path.parent} does not exist"
            logger.error(msg)
            raise FileNotFoundError(msg)

        with open(path, "wb") as file:
            pickle.dump(data, file)

        if verbose:
            logger.info(f"Pickle file {path} has been saved")
    except FileNotFoundError as e:
        msg = f"File {path} not found"
        logger.error(f"{msg}: {e}")
        raise FileNotFoundError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while writing pickle file {path}"
        logger.error(f"{msg}: {e}")
        raise Exception(msg) from e


def read_pkl(path: Path, verbose: bool = False) -> Any:
    """
    Reads a pickle file and returns the data.

    Args:
        path (Path):
            Path to the pickle file.
        verbose (bool):
            Whether to log informational messages.

    Returns:
        Any:
            The pickled data.

    Raises:
        ValueError:
            If the file is not a pickle file.
        FileNotFoundError:
            If the file is not found.
        pickle.PickleError:
            If there is an error unpickling the file.
        Exception:
            If an unexpected error occurs during the read operation.
    """
    if path.suffix not in [".pkl", ".pickle"]:
        msg = f"The file {path} is not a pickle file"
        logger.error(msg)
        raise ValueError(msg)

    try:
        with open(path, "rb") as file:
            data = pickle.load(file)

        if verbose:
            logger.info(f"Pickle file {path} has been loaded")
        return data
    except FileNotFoundError as e:
        msg = f"File {path} not found"
        logger.error(f"{msg}: {e}")
        raise FileNotFoundError(msg) from e
    except pickle.PickleError as e:
        msg = f"Error unpickling file {path}"
        logger.error(f"{msg}: {e}")
        raise pickle.PickleError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while reading pickle file {path}"
        logger.error(f"{msg}: {e}")
        raise Exception(msg) from e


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
        return {key: convert_numpy_to_list(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_list(item) for item in obj]
    else:
        return obj


class TempClassAttribute:
    """
    Utility class the helps to change the value of
    the class attribute only temporarily
    """

    def __init__(self, cls, attribute_name, new_value):
        self.cls = cls
        self.attribute_name = attribute_name
        self.new_value = new_value
        self.original_value = None

    def __enter__(self):
        self.original_value = getattr(self.cls, self.attribute_name)
        setattr(self.cls, self.attribute_name, self.new_value)

    def __exit__(self, exc_type, exc_val, exc_tb):
        setattr(self.cls, self.attribute_name, self.original_value)


def masks_intersection(masks: List[np.ndarray[Union[bool, int]]]) -> np.ndarray[bool]:
    """
    Calculates the resulting mask as an intersection of masks in the input list

    Args:
        masks (List[np.ndarray[Union[bool, int]]]):
            List of masks

    Returns:
        np.ndarray[bool]:
            Resulting mask
    """
    if len(set(len(v) for v in masks)) != 1:
        msg = "Masks must have the same length"
        logger.error(msg)
        raise ValueError(msg)
    return np.array(masks).astype("uint8").sum(axis=0) == len(masks)


def masks_union(masks: List[np.ndarray[Union[bool, int]]]) -> np.ndarray[bool]:
    """
    Calculates the resulting mask as a union of masks in the input list

    Args:
        masks (List[np.ndarray[Union[bool, int]]]):
            List of masks

    Returns:
        np.ndarray[bool]:
            Resulting mask
    """
    if len(set(len(v) for v in masks)) != 1:
        msg = "Masks must have the same length"
        logger.error(msg)
        raise ValueError(msg)
    return np.array(masks).astype("uint8").sum(axis=0) > 0


def get_timestamp_filename() -> str:
    """
    Returns current time as a string that can be used in filenames

    Returns:
        str:
            Current timestamp in format YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def cast_int_to_float(dtype: Any) -> Any:
    """
    Casts an input dtype to a corresponding float dtype
    whenever input dtype is int-like.

    Args:
        dtype (Any):
            Input dtype

    Returns:
        Any:
            Modified dtype
    """

    str_dtype = str(dtype)

    if "int" in str_dtype:
        if "8" in str_dtype:
            return np.float16
        elif "16" in str_dtype:
            return np.float16
        else:
            return np.float32

    return dtype


def check_missing(
    df: pd.DataFrame,
    prefix: str = "",
    level: Literal["warn", "error"] = "error",
) -> None:
    """
    Checks if the dataframe has no missing data.

    Args:
        df (pd.DataFrame):
            DataFrame to check.

    Raises:
        ValueError:
            If missing data has been found
    """
    if df.isnull().sum().sum() > 0:
        null_cnt = df.isnull().sum()
        cols = null_cnt[null_cnt > 0].index.tolist()
        cnt = len(cols)
        msg = f"{prefix}{cnt} columns have missing data: {cols}"

        if level == "error":
            logger.error(msg)
            raise ValueError(msg)
        elif level == "warn":
            logger.warning(msg)
        else:
            raise ValueError(f"Unknown `level`: {level}")
