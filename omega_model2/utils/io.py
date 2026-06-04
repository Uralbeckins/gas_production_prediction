"""I/O utility functions"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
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


def save_yaml(path: Path, data: Dict, verbose: bool = True) -> None:
    """
    Writes a dictionary to a YAML file.

    Args:
        path (Path):
            Path to the YAML file where the data will be written.
        data (Dict):
            The dictionary content to write to the YAML file.
        verbose (bool, optional):
            Whether to log informational messages. Defaults to True.

    Raises:
        ValueError:
            If the file is not a YAML file.
        IOError:
            If there is an error writing to the file.
        yaml.YAMLError:
            If there is an error serializing the dictionary to YAML.
        Exception:
            If an unexpected error occurs.
    """
    if path.suffix not in [".yaml", ".yml"]:
        msg = f"The file {path} is not a YAML file."
        logger.error(msg)
        raise ValueError(msg)

    try:
        with open(path, "w") as file:
            yaml.safe_dump(
                data, file, sort_keys=False, default_flow_style=False
            )
        if verbose:
            logger.info(f"YAML file {path} has been written successfully.")
    except IOError as e:
        msg = f"Error writing to file {path}."
        logger.error(f"{msg}: {e}")
        raise IOError(msg) from e
    except yaml.YAMLError as e:
        msg = f"Error serializing data to YAML file {path}."
        logger.error(f"{msg}: {e}")
        raise yaml.YAMLError(msg) from e
    except Exception as e:
        msg = f"An unexpected error occurred while writing YAML file {path}."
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
