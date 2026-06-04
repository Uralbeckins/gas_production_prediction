"""Utility functions for file I/O and data conversion."""

import json
import pickle
import decimal
import re
from datetime import date, time, datetime
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import yaml

from ..logger import logger


def filter_df(
    df: pd.DataFrame,
    wells: List[str],
    perfs: List[str],
    wells_in: bool,
    perfs_in: bool,
) -> pd.DataFrame:

    if len(wells) > 0:
        if wells_in:
            mask = df["well_id"].isin(wells)
        else:
            mask = ~df["well_id"].isin(wells)
        df = df.loc[mask].reset_index(drop=True)

    if len(perfs) > 0:
        if perfs_in:
            mask = df["well_IJK"].isin(perfs)
        else:
            mask = ~df["well_IJK"].isin(perfs)
        df = df.loc[mask].reset_index(drop=True)

    return df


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


class CustomSafeLoader(yaml.SafeLoader):
    """Custom SafeLoader that supports select Python-specific tags safely.

    Supports:
    - !!python/tuple
    - !!python/set
    - !!python/complex
    - !!python/decimal
    - !!python/datetime
    - !!python/date
    - !!python/time
    - !!python/regex

    Note: This is still safe because we only allow specific, controlled tags
    and don't execute arbitrary Python code.
    """

    def construct_python_tuple(self, node):
        return tuple(self.construct_sequence(node))

    def construct_python_set(self, node):
        return set(self.construct_sequence(node))

    def construct_python_complex(self, node):
        """Handle complex numbers in format: !!python/complex "1+2j" """
        value = self.construct_scalar(node)
        return complex(value)

    def construct_python_decimal(self, node):
        """Handle decimal numbers: !!python/decimal "3.14" """
        value = self.construct_scalar(node)
        return decimal.Decimal(value)

    def construct_python_datetime(self, node):
        """Handle datetime: !!python/datetime "2023-12-25T14:30:00" """
        value = self.construct_scalar(node)
        return datetime.fromisoformat(value)

    def construct_python_date(self, node):
        """Handle date: !!python/date "2023-12-25" """
        value = self.construct_scalar(node)
        return date.fromisoformat(value)

    def construct_python_time(self, node):
        """Handle time: !!python/time "14:30:00" """
        value = self.construct_scalar(node)
        return time.fromisoformat(value)

    def construct_python_regex(self, node):
        """Handle regex patterns: !!python/regex "^test.*$" """
        value = self.construct_scalar(node)
        return re.compile(value)


# Register constructors for CustomSafeLoader with full tag URIs
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", CustomSafeLoader.construct_python_tuple
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/set", CustomSafeLoader.construct_python_set
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/complex",
    CustomSafeLoader.construct_python_complex,
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/decimal",
    CustomSafeLoader.construct_python_decimal,
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/datetime",
    CustomSafeLoader.construct_python_datetime,
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/date", CustomSafeLoader.construct_python_date
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/time", CustomSafeLoader.construct_python_time
)
CustomSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/regex", CustomSafeLoader.construct_python_regex
)


def read_yaml(
    path: Union[str, Path],
    verbose: bool = False,
    return_loader: bool = False,
) -> Dict[Any, Any]:
    """
    Reads a yaml file, and returns a dict with support for Python-specific tags.

    Args:
        path:
            Path to the yaml file (Path, str, or importlib.resources path).
        verbose (bool):
            Whether to do any info logs.
        return_loader (bool):
            If True, returns a tuple of (content, loader_instance).
            Useful for debugging or custom processing.

    Returns:
        Dict[Any, Any]:
            The yaml content as a dict.
        or if return_loader=True:
            Tuple[Dict[Any, Any], yaml.Loader]:
                The yaml content and the loader instance used.

    Raises:
        ValueError:
            If the file is not a YAML file or invalid loader_type specified.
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
        loader_instance = None

        if hasattr(path, "read_text") and not isinstance(path, Path):
            # importlib.resources path object
            content_text = path.read_text()
            if return_loader:
                loader_instance = CustomSafeLoader(content_text)
                content = loader_instance.get_single_data()
            else:
                content = yaml.load(content_text, Loader=CustomSafeLoader)
        else:
            # Regular Path object
            with open(path, "r") as file:
                if return_loader:
                    loader_instance = CustomSafeLoader(file)
                    content = loader_instance.get_single_data()
                else:
                    content = yaml.load(file, Loader=CustomSafeLoader)

        if verbose:
            logger.info(f"YAML file {path} has been loaded")

        if return_loader and loader_instance:
            return content, loader_instance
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


def save_yaml(
    data: Dict[Any, Any],
    path: Union[str, Path],
    verbose: bool = False,
    default_flow_style: bool = False,
    sort_keys: bool = False,
) -> None:
    """
    Saves a dict to a yaml file.

    Args:
        data:
            The dictionary to save.
        path:
            Path to the yaml file.
        verbose (bool):
            Whether to do any info logs.
        default_flow_style (bool):
            If True, uses flow style for nested structures.
        sort_keys (bool):
            If True, sorts keys alphabetically.

    Raises:
        ValueError:
            If the file path does not have a YAML extension.
        yaml.YAMLError:
            If there is an error writing the yaml file.
    """

    if isinstance(path, str):
        path = Path(path)

    path_str = str(path)
    if not any(path_str.endswith(ext) for ext in [".yaml", ".yml"]):
        msg = f"The file {path} is not a YAML file"
        logger.error(msg)
        raise ValueError(msg)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as file:
            yaml.dump(
                data,
                file,
                default_flow_style=default_flow_style,
                sort_keys=sort_keys,
                allow_unicode=True,
            )

        if verbose:
            logger.info(f"YAML file {path} has been saved")

    except yaml.YAMLError as e:
        msg = f"Error writing YAML file {path}"
        logger.error(f"{msg}: {e}")
        raise yaml.YAMLError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while saving YAML file {path}"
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
        return {
            key: convert_numpy_to_list(value) for key, value in obj.items()
        }
    elif isinstance(obj, list):
        return [convert_numpy_to_list(item) for item in obj]
    else:
        return obj


def concat_yaml_files(path: Path, filename: str):

    files = path.glob("*/*.yaml")

    perfs = {}

    for filepath in files:

        well_perfs = read_yaml(path=filepath)

        perfs.update(well_perfs)

    save_yaml(path=path / f"{filename}.yaml", data=perfs)
