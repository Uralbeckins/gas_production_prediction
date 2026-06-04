"""Base parser module providing common parsing functionality."""

from abc import ABC
from pathlib import Path
from typing import Literal, Optional

from ..errors import ParsingError
from ..logger import get_logger
from .settings import BaseParserConfig, get_parser_config

logger = get_logger("omega_parser.base_parser")


class BaseParser(ABC):
    """
    Abstract base class for all parsers in the omega_parser package.

    Provides common initialization, validation, and file extension checking
    functionality that all concrete parser implementations inherit.

    Attributes:
        verbose (Literal[0, 1, 2]):
            Verbosity level for logging (0=silent, 1=info, 2=debug).
        data_dir (Path):
            Directory containing the data files to parse.
        config (BaseParserConfig):
            Parser-specific configuration loaded from settings.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        verbose: Literal[0, 1, 2] = 1,
        do_cleaning: bool = False,
    ) -> None:
        """
        Initialize the base parser with validation.

        Args:
            data_dir (Optional[Path], optional):
                Path to directory containing data files.
            verbose (Literal[0, 1, 2]):
                Logging verbosity level (0=silent, 1=info, 2=debug).
            do_cleaning (bool):
                Whether to do cleaning (like in Cleaner class),
                Defaults to False.

        Raises:
            ValueError:
                If verbose level is not 0, 1, or 2.
            TypeError:
                If data_dir is not a Path object.
            OSError:
                If data_dir doesn't exist or is not a directory.
        """
        self.verbose = verbose
        self.data_dir = data_dir
        self.do_cleaning = do_cleaning
        self._validate_init()

        self.config: BaseParserConfig = get_parser_config(self.__class__.__name__)

    def _validate_init(self) -> None:
        """
        Validate initialization parameters.

        Checks that verbose level is valid and data_dir exists and is a directory.

        Raises:
            ValueError:
                If verbose level is not 0, 1, or 2.
            TypeError:
                If data_dir is not a Path object.
            OSError:
                If data_dir doesn't exist or is not a directory.
        """
        if self.verbose not in [0, 1, 2]:
            msg = f"verbose must be an int from 0 to 2, got {self.verbose}"
            logger.error(msg)
            raise ValueError(msg)

        if self.data_dir is not None:
            if not isinstance(self.data_dir, Path):
                msg = f"data_dir must be Path, got {type(self.data_dir)}"
                logger.error(msg)
                raise TypeError(msg)

            if not self.data_dir.exists():
                msg = f"data_dir does not exist: {self.data_dir}"
                logger.error(msg)
                raise OSError(msg)

            if not self.data_dir.is_dir():
                msg = f"data_dir must be a directory: {self.data_dir}"
                logger.error(msg)
                raise OSError(msg)

        if not isinstance(self.do_cleaning, bool):
            msg = f"do_cleaning must be bool, got {type(self.do_cleaning)}"
            logger.error(msg)
            raise TypeError(msg)

    def _check_file_extension(self, path: Path) -> None:
        """
        Validate that the file has an allowed extension.

        Args:
            path (Path):
                Path to the file to check.

        Raises:
            ParsingError:
                If file extension is not in allowed extensions list.
        """
        if path.suffix not in self.config.extensions:
            msg = f"The file {path} has an invalid extension"
            logger.error(msg)
            raise ParsingError(msg)
