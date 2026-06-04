from abc import ABC, abstractmethod
from configparser import ConfigParser
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ...errors import ParsingError
from ...logger import logger
from ...parsers.base import BaseParser


class BaseResParser(BaseParser, ABC):
    """
    Base parser for RES files (with corresponding META file)
    """

    def __init__(
        self,
        history_data_dir: Optional[Path] = None,
        *args,
        **kwargs,
    ) -> None:
        """
        Initializes the BaseResParser

        Args:
            history_data_dir (Optional[Path], optional):
                Path to a history data directory with the history related results.
                If specified, then the history .meta file with the forecast .meta
                file (located in the data_dir) are used to define the number of the
                timestamps in the forecast .res file. Defaults to None.
        """
        super().__init__(*args, **kwargs)
        self.history_data_dir = history_data_dir

    def _print_dataframe_size(self, df: pd.DataFrame) -> None:
        """Log the memory usage of a DataFrame.

        Args:
            df (pd.DataFrame):
                DataFrame to analyze memory usage for.
        """
        df_size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        if self.verbose >= 1:
            logger.info(f"DataFrame size: {df_size_mb:.2f} MB")

    def _read_metafile(self, path: Path) -> ConfigParser:
        """
        Reads META file.

        Args:
            path (Path):
                Path to META file.

        Returns:
            pd.DataFrame:
                Read content of a file as pandas dataframe.
        """

        if self.verbose >= 1:
            logger.info("---> Reading .meta file ...")

        if not isinstance(path, Path):
            msg = f"path must be a Path, got {type(path)}"
            logger.error(msg)
            raise TypeError(msg)
        elif not path.is_file():
            msg = f"path must be a path to a file: {path}"
            logger.error(msg)
            raise ValueError(msg)
        elif path.suffix.lower() != ".meta":
            msg = f"path must be a .meta file, got {path.suffix}"
            logger.error(msg)
            raise ValueError(msg)

        config = ConfigParser(strict=False)
        config.read(path)

        if self.verbose >= 1:
            logger.info("<--- .meta file has been read")

        return config

    @abstractmethod
    def _read_resfile(
        self,
        path: Path,
        metaconfig: ConfigParser,
        history_metaconfig: Optional[ConfigParser] = None,
    ) -> Any:
        """
        Reads the binary .res file.
        Function must be completed by the child classes.

        Args:
            path (Path):
                Path to .res file.
            metaconfig (ConfigParser):
                Contents of the parsed .meta file.
            history_metaconfig (Optional[ConfigParser]):
                Contents of the parsed .meta file for the history model (if
                history_data_dir is specified). Defaults to None.

        Returns:
            Any:
                Parsed data.
        """

    def read(self, **kwargs) -> Any:
        """
        Read and parses related files.

        Returns:
            Any:
                Parsed data.

        Raises:
            FileNotFoundError:
                If the specified file is not found.
            IOError:
                If an I/O error occurs during file reading.
            ParsingError:
                If parsing encounters unexpected file format.
            Exception:
                If any other unexpected error occurs.
        """
        try:

            # Read the .meta file
            path = self.data_dir / f"{self.config.resfile_name}.meta"
            metaconfig = self._read_metafile(path=path)

            # Read the .meta file for history (if specified)
            history_metaconfig = None
            if self.history_data_dir is not None:
                path = self.history_data_dir / f"{self.config.resfile_name}.meta"
                history_metaconfig = self._read_metafile(path=path)

            # Read the .res file
            path = self.data_dir / f"{self.config.resfile_name}.res"
            data = self._read_resfile(
                path=path,
                metaconfig=metaconfig,
                history_metaconfig=history_metaconfig,
                **kwargs,
            )

            if self.verbose >= 1:
                logger.info(f"Data has been parsed")
            return data

        except FileNotFoundError as e:
            msg = f"File {path} not found"
            logger.error(f"{msg}: {e}")
            raise FileNotFoundError(msg) from e
        except IOError as e:
            msg = f"An I/O error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise IOError(msg) from e
        except ParsingError as e:
            msg = f"A error occurred while parsing file"
            logger.error(f"{msg}: {e}")
            raise ParsingError(msg) from e
        except Exception as e:
            msg = f"An unexpected error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise Exception(msg) from e
