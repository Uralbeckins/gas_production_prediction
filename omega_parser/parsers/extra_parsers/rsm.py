"""RSM file parser for TNavigator simulation model output files.

This module provides functionality to parse RSM files,
which contain time-series data from simulation runs including production
rates, pressures, and other properties organized in sections with metadata.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ...errors import ParsingError
from ...logger import get_logger
from ..base import BaseParser

logger = get_logger("omega_parser.rsm_parser")


class RSMParser(BaseParser):
    """Parser for RSM output files.

    RSM files contain structured time-series data from simulation runs,
    typically including production rates, pressures, saturations, and other
    properties. The files are organized in sections with column headers, units,
    multipliers, object names, and FIPNUM region identifiers followed by timestamped
    data rows.

    The parser handles:
    - Multi-level column headers with field names, units, objects, and region IDs
    - Multiplier values for data scaling
    - Date parsing from DD-MMM-YYYY format
    - Section-based data organization
    - Case-insensitive file matching
    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the RSM parser.

        Args:
            *args:
                Variable length argument list passed to BaseParser.
            **kwargs:
                Arbitrary keyword arguments passed to BaseParser.
        """
        super().__init__(*args, **kwargs)

    @staticmethod
    def _count_lines(filepath: Path) -> int:
        """Count the total number of lines in a file.

        Args:
            filepath (Path):
                Path to the file to count lines in.

        Returns:
            int:
                Total number of lines in the file.
        """
        with open(filepath, "r") as f:
            return sum(1 for _ in f)

    @staticmethod
    def _skip_line(line: str, skip_empty: bool) -> bool:
        """Check if a line should be skipped during parsing.

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line should be skipped, False otherwise.
        """
        if (line == "1") or ("--" in line):
            return True
        elif skip_empty and (len(line.lstrip().rstrip()) == 0):
            return True
        return False

    @staticmethod
    def _is_separator_line(line: str) -> bool:
        """Check if a line is a separator line (contains '--').

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line is a separator line, False otherwise.
        """
        return "--" in line

    @staticmethod
    def _is_section_start(line: str) -> bool:
        """Check if a line marks the start of a new section.

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line starts a new section, False otherwise.
        """
        return "SUMMARY OF RUN" in line

    @staticmethod
    def _is_empty_line(line: str) -> bool:
        """Check if a line is empty (only whitespace).

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line is empty, False otherwise.
        """
        return len(line.lstrip().rstrip()) == 0

    @staticmethod
    def _is_muplipliers_line(line: str) -> bool:
        """Check if a line contains multiplier values (marked with '**').

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line contains multipliers, False otherwise.
        """
        return "**" in line

    @staticmethod
    def _is_data_line(line: str) -> bool:
        """Check if a line contains timestamped data (starts with date pattern).

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line contains timestamped data, False otherwise.
        """
        return bool(re.match(r"^\d{2}-[A-Z]{3}-\d{4}", line.lstrip(), re.IGNORECASE))

    @staticmethod
    def _add_duplicate_id_field(df: pd.DataFrame) -> pd.DataFrame:
        """Add a duplicate ID field to handle duplicate column names in MultiIndex.

        Args:
            df (pd.DataFrame):
                DataFrame with potentially duplicate column names.

        Returns:
            pd.DataFrame:
                DataFrame with an additional level in the MultiIndex
                for duplicate identification.
        """
        cols = df.columns

        # Get existing names
        if isinstance(cols, pd.MultiIndex):
            existing_names = list(cols.names)
            col_tuples = cols.tolist()
        else:
            existing_names = [cols.name] if cols.name else [None]
            col_tuples = [(col,) for col in cols]

        # Add new name for duplicate level
        new_names = existing_names + ["duplicate_id"]

        # Count occurrences and add duplicate counter
        seen = {}
        new_cols = []

        for col_tuple in col_tuples:
            if col_tuple in seen:
                seen[col_tuple] += 1
                new_col = col_tuple + (seen[col_tuple],)
            else:
                seen[col_tuple] = 0
                new_col = col_tuple + (0,)
            new_cols.append(new_col)

        # Create new MultiIndex with preserved names
        df.columns = pd.MultiIndex.from_tuples(new_cols, names=new_names)
        return df

    @staticmethod
    def _get_case_insensitive_filename(path: Path) -> Path:
        """Find a file with case-insensitive filename matching.

        Args:
            path (Path):
                The target path to search for.

        Returns:
            Path:
                The actual path of the found file.

        Raises:
            FileNotFoundError:
                If no matching file is found.
        """
        dir_path = path.parent
        target_filename = path.name.lower()

        # Search for files with matching name (case-insensitive)
        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.name.lower() == target_filename:
                return file_path

        # logger.warning(f"File not found and will be skipped: {path}")
        # return None
        msg = f"File not found: {path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    def _read_line(
        self,
        f,
        line_id: int,
        lstrip: bool = True,
        rstrip: bool = True,
        skip_empty: bool = True,
    ) -> Tuple[str, int]:
        """Read and decode a line from file with optional whitespace stripping.

        Args:
            f:
                File object to read from.
            line_id (int):
                Current line number for tracking.
            lstrip (bool):
                Whether to strip leading whitespace.
            rstrip (bool):
                Whether to strip trailing whitespace.

        Returns:
            Tuple[str, int]:
                Decoded line content and incremented line ID.
        """
        while line_id + 1 <= self._lines_count - self.config.end_of_file_offset:
            raw_content = f.readline()
            decoded_content = raw_content.decode("utf-8", errors="ignore")
            if lstrip:
                decoded_content = decoded_content.lstrip()
            if rstrip:
                decoded_content = decoded_content.rstrip()
            self._pbar.update(1)
            line_id += 1
            if not self._skip_line(decoded_content, skip_empty=skip_empty):
                break
        return decoded_content, line_id

    @staticmethod
    def _find_word_positions(line: str) -> Tuple[List[int], List[str]]:
        """Find starting positions of words using regex.

        Args:
            line (str):
                The line to analyze.

        Returns:
            Tuple[List[int], List[str]]:
                Lists of word positions and words found.
        """
        positions = []
        words = []

        # Find all word matches with their positions
        for match in re.finditer(r"\S+", line):
            positions.append(match.start())
            words.append(match.group())

        return positions, words

    @staticmethod
    def _extract_multipliers(data: List[str]) -> List[float]:
        """Extract multiplier values from strings containing '**' notation.

        Args:
            data (List[str]): List of multiplier strings (e.g., '**E3', '**E-2').

        Returns:
            List[float]: List of numeric multiplier values.
        """
        return list(map(lambda x: eval("1" + x), data))

    @staticmethod
    def _find_fipnum_region_ids_at_positions(
        line: str,
        positions: List[int],
        line_id: int,
    ) -> Tuple[List[int], List[str]]:
        """Extract FIPNUM region IDs from specific positions in a line.

        Args:
            line (str):
                The line containing FIPNUM region data.
            positions (List[int]):
                Column positions to extract data from.
            line_id (int):
                Current line number for error reporting.

        Returns:
            Tuple[List[int], List[str]]:
                Updated positions and region ID strings.

        Raises:
            ParsingError:
                If more than 2 region IDs are found in a column.
        """
        words = []

        positions.append(len(line))

        for i in range(len(positions) - 1):
            start = positions[i]
            end = positions[i + 1]
            content = line[start:end]
            region = list(map(int, content.lstrip().rstrip().split()))
            if len(region) == 0:
                region = [None, None, None]
            elif len(region) == 1:
                region.append(None)
                region.append(None)
            elif len(region) == 2:
                region.append(None)
            elif len(region) >= 4:
                msg = (
                    f"Expected to have no more than 3 region ids for FIPNUM, got {len(region)}: "
                    f"(line_id: {line_id}, start: {start}, end: {end}, content: '{content}')"
                )
                logger.error(msg)
                raise ParsingError(msg)

            words.append("/".join(list(map(str, region))))

        return positions[:-1], words

    def _print_dataframe_size(self, df: pd.DataFrame) -> None:
        """Log the memory usage of a DataFrame.

        Args:
            df (pd.DataFrame):
                DataFrame to analyze memory usage for.
        """
        df_size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        if self.verbose >= 1:
            logger.info(f"DataFrame size: {df_size_mb:.2f} MB")

    @staticmethod
    def _parse_data_line(line: str) -> Tuple[str, List[str]]:
        """Parse a single data line containing timestamp and values.

        Args:
            line (str):
                Line containing date and numeric values.

        Returns:
            Tuple[str, List[str]]:
                Formatted date string and array of values.
        """
        values = re.sub(r" +", " ", line.rstrip().lstrip()).split()

        return values[0], values[1:]

    def _parse_data_lines(
        self, f, line: str, line_id: int
    ) -> Tuple[List[str], np.array, int]:
        """Parse all data lines in a section until separator is found.

        Args:
            f:
                File object to read from.
            line_id (int):
                Current line number.

        Returns:
            Tuple[List[str], List[List[str]], int]:
                Date indexes, data values, and updated line ID.

        Raises:
            ParsingError:
                If unexpected line format is encountered.
        """
        values = []
        indexes = []

        while line_id + 1 <= self._lines_count - self.config.end_of_file_offset:
            if self._is_data_line(line):
                index, vals = self._parse_data_line(line)
                indexes.append(index)
                values.append(vals)
            elif self._is_section_start(line):
                break
            else:
                msg = (
                    "Expected to meet a section start line after the data lines: "
                    f"(line_id: {line_id}, line: '{line}')"
                )
                logger.error(msg)
                raise ParsingError(msg)
            line, line_id = self._read_line(f, line_id)

        return indexes, values, line, line_id

    def _parse_columns_info(
        self,
        f,
        line: str,
        line_id: int,
    ) -> Tuple[pd.MultiIndex, np.array, int]:
        """Parse column information including field names, units, multipliers, and FIPNUM data.

        Args:
            f:
                File object to read from.
            line_id (int):
                Current line number.

        Returns:
            Tuple[pd.MultiIndex, np.array, int]:
                Column MultiIndex, multipliers array, and updated line ID.

        Raises:
            ParsingError:
                If column parsing encounters unexpected format.
        """
        has_multipliers = False
        has_fipnum = False

        # Line 1: Fields
        line, line_id = self._read_line(f, line_id, lstrip=False, skip_empty=False)
        positions, data = self._find_word_positions(line)
        data = data[1:]
        initial_positions = positions[1:]

        # Dataframe to store parsed data
        df = pd.DataFrame(
            index=initial_positions,
            columns=[
                "field",
                "unit",
                "multipier",
                "object",
                "fipnum",
            ],
        )
        df["field"] = data
        df["multipier"] = 1

        # Line 2: Units (can be empty)
        line, line_id = self._read_line(f, line_id, lstrip=False, skip_empty=False)
        if not self._is_empty_line(line):
            positions, data = self._find_word_positions(line)
            df.loc[positions, "unit"] = data

        # Line 3:
        line, line_id = self._read_line(f, line_id, lstrip=False, skip_empty=False)
        if not self._is_empty_line(line):
            if self._is_muplipliers_line(line):
                # Line 3: Mulipliers line
                has_multipliers = True
                positions, data = self._find_word_positions(line)
                data = self._extract_multipliers(data)
                df.loc[positions, "multipier"] = data
            else:
                # Line 3: Object name
                positions, data = self._find_word_positions(line)
                df.loc[positions, "object"] = data
                has_fipnum = "FIPNUM" in data

        # (if Line 3 has multipliers data)
        if has_multipliers:

            # Line 4: Object name
            line, line_id = self._read_line(f, line_id, lstrip=False, skip_empty=False)
            if not self._is_empty_line(line):
                positions, data = self._find_word_positions(line)
                df.loc[positions, "object"] = data
                has_fipnum = "FIPNUM" in data

        # Line 4 or 5: FIPNUM region id
        line, line_id = self._read_line(f, line_id, lstrip=False, skip_empty=False)
        if not self._is_empty_line(line):
            positions, data = self._find_fipnum_region_ids_at_positions(
                line, initial_positions, line_id
            )
            df.loc[positions, "fipnum"] = data

        # Parsing until the delimiter (should Line 5 or Line 6) or end of file:
        i = 0
        while line_id + 1 <= self._lines_count - self.config.end_of_file_offset:
            line, line_id = self._read_line(f, line_id, lstrip=False)
            if self._is_data_line(line):
                break

        # Extract the multipliers data from the dataframe
        multiplier = df["multipier"].values.flatten()
        del df["multipier"]

        # Reform a dataframe into a Tuple
        columns = df.fillna("").apply(tuple, axis=1).tolist()
        columns = pd.MultiIndex.from_tuples(
            columns, names=["field", "unit", "object", "fipnum"]
        )

        return columns, multiplier, line, line_id

    def _parse(self, path: Path) -> pd.DataFrame:
        """Parse an RSM file and return a DataFrame with time-series data.

        Args:
            path (Path):
                Path to the RSM file to parse.

        Returns:
            pd.DataFrame:
                DataFrame with MultiIndex columns and timestamped data.

        Raises:
            ParsingError:
                If file parsing encounters unexpected format.
            FileNotFoundError:
                If the specified file is not found.
        """
        case_insensitive_path = self._get_case_insensitive_filename(path)

        if case_insensitive_path:

            # Determine the number of lines
            self._lines_count = self._count_lines(case_insensitive_path)
            if self.verbose >= 1:
                logger.info(f"Number of lines: {self._lines_count}")

            # Empty dataframes to store the data
            df = []

            with open(case_insensitive_path, "rb") as f:

                line_id = -1

                with tqdm(
                    total=self._lines_count,
                    desc="Parsing RSM file",
                    unit="lines",
                ) as self._pbar:

                    # Parse until first informative line
                    line, line_id = self._read_line(f, line_id)

                    # Parse until the end of the file
                    while (
                        line_id + 1
                        <= self._lines_count - self.config.end_of_file_offset
                    ):

                        # Check if it is a section start
                        if self._is_section_start(line):

                            # Parse a part with columns description
                            columns, multiplier, line, line_id = (
                                self._parse_columns_info(f, line, line_id)
                            )

                            # Parse a part with data lines
                            indexes, values, line, line_id = self._parse_data_lines(
                                f,
                                line,
                                line_id,
                            )

                            # Add parsed data to the dataframe
                            df_new = pd.DataFrame(
                                data=values,
                                index=indexes,
                                columns=columns,
                                dtype=float,
                            )

                            # Apply multipliers
                            df_new *= multiplier

                            df.append(df_new)

            # Merge all dataframes into a single one
            df = pd.concat(df, axis=1)

            # Convert index dtype to datetime
            df.index = pd.to_datetime(df.index)

            # Add duplicate id col
            df = self._add_duplicate_id_field(df)

            return df

        else:
            return None

    def read(
        self, rel_file_path: Path, eval_data_size: bool = False
    ) -> Union[pd.DataFrame, None]:
        """Read and parse an RSM file.

        Args:
            rel_file_path (Path):
                Relative path to the RSM file within the data directory.
            eval_data_size (bool):
                Whether to eval the size of the resulting dataframe.
                Defaults to False

        Returns:
            Union[pd.DataFrame, None]:
                Parsed DataFrame with time-series data, or None if no data found.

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
            path = Path(self.data_dir, rel_file_path)
            self._check_file_extension(path=path)
            df = self._parse(path)
            if isinstance(df, pd.DataFrame) and not df.empty:

                if self.verbose >= 1:
                    logger.info(f"Data has been parsed from {rel_file_path} ")
                    if eval_data_size:
                        self._print_dataframe_size(df)
                return df
            else:
                if self.verbose >= 1:
                    logger.warning(f"No data was parsed from {rel_file_path}")
        except FileNotFoundError as e:
            msg = f"File {path} not found"
            logger.error(f"{msg}: {e}")
            raise FileNotFoundError(msg) from e
        except IOError as e:
            msg = f"An I/O error occurred while reading file {path}"
            logger.error(f"{msg}: {e}")
            raise IOError(msg) from e
        except ParsingError as e:
            msg = f"A error occurred while parsing file {path}"
            logger.error(f"{msg}: {e}")
            raise ParsingError(msg) from e
        except Exception as e:
            msg = f"An unexpected error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise Exception(msg) from e
