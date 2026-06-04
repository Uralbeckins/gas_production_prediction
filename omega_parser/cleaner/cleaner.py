"""
Cleaner for cleaning TNavigator model files (e.g. from comments)
"""

from pathlib import Path
from typing import List, Optional

from tqdm.std import tqdm

from ..logger import get_logger
from ..utils.parser import ParsingUtils

logger = get_logger("omega_parser.cleaner")


class Cleaner:
    """
    Cleaner is a class for cleaning Eclipse model files.
    The following is removed:
    - all comments
    - extra spaces (if not essential for parsing)
    - leading and trailing spaces
    - content to the right of the first separator symbol

    Cleaner is able to:
    - detect valid model files
    - raise an error if a file has a valid extension but can not be read
    - clean them
    - save them preserving the relative files structure

    Attributes:
        EXTENSIONS (List[str]):
            List of all valid file extensions
        ENCODINGS (List[str]):
            List of all valid encodings
        utils (ParsingUtils):
            Class with special parsing utils
    """

    EXTENSIONS = [".data", ".inc", ".grdecl", ".map", ".vfp"]
    ENCODINGS = ["utf-8", "latin-1", "cp1252"]

    def __init__(self) -> None:
        """
        Initializes the Cleaner with utils
        """
        self.utils = ParsingUtils()

    def _validate_args(self, data_dir: Path, output_dir: Optional[Path]) -> None:
        """
        Validate data passed to clean method
        """
        if not isinstance(data_dir, Path):
            msg = f"data_dir must be Path, got {type(data_dir)}"
            logger.error(msg)
            raise TypeError(msg)
        if data_dir.is_file():
            msg = f"data_dir must be path to a directory, not to a file: {data_dir}"
            logger.error(msg)
            raise OSError(msg)
        if not data_dir.exists():
            msg = f"data_dir does not exists: {data_dir}"
            logger.error(msg)
            raise OSError(msg)
        if output_dir is not None:
            if not isinstance(output_dir, Path):
                msg = f"output_dir must be Path, got {type(output_dir)}"
                logger.error(msg)
                raise TypeError(msg)
            if output_dir.is_file():
                msg = f"output_dir must be path to a directory, not to a file: {output_dir}"
                logger.error(msg)
                raise OSError(msg)
            if not output_dir.exists():
                msg = f"output_dir does not exists: {output_dir}"
                logger.error(msg)
                raise OSError(msg)

    def _get_dir_files(self, data_dir: Path) -> List[Path]:
        """
        Returns a list of relative paths to valid files in the data_dir

        Returns:
            List[Path]:
                List with relative paths to valid files.
        """
        files = [f.relative_to(data_dir) for f in data_dir.glob("**/*") if f.is_file()]
        files = [v for v in files if v.suffix.lower() in self.EXTENSIONS]
        return files

    def clean(self, data_dir: Path, output_dir: Optional[Path] = None) -> None:
        """
        Main method to clean and save cleaned model data within data_dir

        Args:
            data_dir (Path):
                Path to a directory with model data.
            output_dir (Optional[Path], optional):
                Path to a directory where to save cleaned data. Defaults to None.
        """

        self._validate_args(data_dir=data_dir, output_dir=output_dir)

        if output_dir is None:
            output_dir = data_dir.parent / "output"
            output_dir.mkdir(exist_ok=True, parents=False)

        files = self._get_dir_files(data_dir=data_dir)

        if len(files) == 0:
            msg = f"No valid files found within data_dir: {data_dir}"
            logger.warning(msg)
            return

        iterator = tqdm(files, total=len(files), leave=True, desc="Cleaning files")
        iterator.set_postfix({"File": None})
        for rel_path in iterator:

            iterator.set_postfix({"File": rel_path.name})

            try:
                self.process_file(
                    path=data_dir / rel_path,
                    output_path=output_dir / rel_path,
                )
            except Exception as e:
                msg = f"There was an error while processing file: {data_dir / rel_path}"
                logger.error(msg)
                raise Exception(msg) from e

    def read_file(self, path: Path) -> List[str]:
        """
        Reads model file

        Args:
            path (Path):
                Path to a model file.

        Returns:
            List[str]:
                Splitted content of a file.
        """

        for encoding in self.ENCODINGS:
            try:
                with open(path, "rb") as f:
                    data = f.read()
                data = data.decode(encoding, errors="ignore")
                return data.splitlines()
            except UnicodeDecodeError:
                continue  # Try next encoding
            except IOError as e:
                msg = f"IOError while reading file: {path}"
                logger.error(msg)
                raise IOError(msg) from e

        msg = f"UnicodeDecodeError while reading file: {path}"
        logger.error(msg)
        raise UnicodeDecodeError(msg) from e

    def save_file(self, data: List[str], path: Path) -> None:
        """
        Saves cleaned model data to specified path

        Args:
            data (List[str]):
                Cleaned model data
            path (Path):
                Save path
        """
        path.parent.mkdir(exist_ok=True, parents=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(data))

    def process_file(self, path: Path, output_path: Path) -> None:
        """
        Processes a valid model file

        Args:
            path (Path):
                Path to a model file
            output_path (Path):
                Save path where to save cleaned data
        """

        if output_path.exists():
            return

        lines = self.read_file(path)

        for i in tqdm(range(len(lines)), total=len(lines), leave=False):
            lines[i] = self.utils.clean(lines[i])

        self.save_file(data=lines, path=output_path)
