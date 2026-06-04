"""RSM file parser for TNavigator simulation model output files.
Uses multiprocessing approach with batched data when parsing.
Works roughly 4-8x faster than RSMParser in rsm.py

This module provides functionality to parse RSM files,
which contain time-series data from simulation runs including production
rates, pressures, and other properties organized in sections with metadata.
"""

import re
from datetime import datetime
from decimal import Decimal
from functools import partial
from multiprocessing import Manager, Pool, Queue, cpu_count
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ...errors import ParsingError
from ...logger import get_logger
from ..base import BaseParser

logger = get_logger("omega_parser.rsm_parser")


def _parse_data_lines(
    lines: List[str],
    line_id: int,
) -> Tuple[List[str], List[List[str]]]:
    """
    Parses all data lines in the block starting from line_id.

    Args:
        lines (List[str]):
            List of lines for a block
        line_id (int):
            Current line number.

    Returns:
        Tuple[List[str], List[List[str]]]:
            Date indexes, data values.
    """
    values = []
    indexes = []
    line_id -= 1

    while line_id < len(lines):
        line = lines[line_id].strip()
        if bool(re.match(r"^\d{2}-[A-Z]{3}-\d{4}", line.lstrip(), re.IGNORECASE)):
            vals = re.sub(r" +", " ", line.rstrip().lstrip()).split()
            indexes.append(vals[0])
            values.append(vals[1:])
        line_id += 1

    return indexes, values


def _find_fipnum_region_ids_at_positions(
    line: str,
    positions: List[int],
    line_id: int,
) -> Tuple[List[int], List[str]]:
    """
    Extracts FIPNUM region IDs from specific positions in a line.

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


def _find_word_positions(line: str) -> Tuple[List[int], List[str]]:
    """
    Find starting positions of words using regex.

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


def _parse_columns_info(
    lines: List[str],
    line_id: int,
) -> Tuple[pd.MultiIndex, np.array, int]:
    """
    Parse column information including field names, units, multipliers, and FIPNUM data.

    Args:
        lines (List[str]):
            List of lines for a block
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
    line = lines[line_id].rstrip()
    line_id += 1
    positions, data = _find_word_positions(line)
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
    line = lines[line_id].rstrip()
    line_id += 1
    if len(line.lstrip().rstrip()) > 0:
        positions, data = _find_word_positions(line)
        df.loc[positions, "unit"] = data

    # Line 3:
    line = lines[line_id].rstrip()
    line_id += 1
    if len(line.lstrip().rstrip()) > 0:
        if "**" in line:
            # Line 3: Mulipliers line
            has_multipliers = True
            positions, data = _find_word_positions(line)
            data = list(map(lambda x: eval("1" + x), data))
            df.loc[positions, "multipier"] = data
        else:
            # Line 3: Object name
            positions, data = _find_word_positions(line)
            df.loc[positions, "object"] = data
            has_fipnum = "FIPNUM" in data

    # (if Line 3 has multipliers data)
    if has_multipliers:

        # Line 4: Object name
        line = lines[line_id].rstrip()
        line_id += 1
        if len(line.lstrip().rstrip()) > 0:
            positions, data = _find_word_positions(line)
            df.loc[positions, "object"] = data
            has_fipnum = "FIPNUM" in data

    # Line 4 or 5: FIPNUM region id
    line = lines[line_id].rstrip()
    line_id += 1
    if len(line.lstrip().rstrip()) > 0:
        positions, data = _find_fipnum_region_ids_at_positions(
            line, initial_positions, line_id
        )
        df.loc[positions, "fipnum"] = data

    # Parsing until the delimiter (should Line 5 or Line 6) or end of file:
    while line_id + 1 <= len(lines):
        if bool(re.match(r"^\d{2}-[A-Z]{3}-\d{4}", line.lstrip(), re.IGNORECASE)):
            break
        line = lines[line_id].rstrip()
        line_id += 1

    # Extract the multipliers data from the dataframe
    multiplier = df["multipier"].values.flatten()
    del df["multipier"]

    # Reform a dataframe into a Tuple
    columns = df.fillna("").apply(tuple, axis=1).tolist()

    return columns, multiplier, line_id


def _parse_block(block: List[str]) -> pd.DataFrame:
    """
    Parses data in the give block of RSM data.

    Args:
        block (List[str]):
            List of lines in the block

    Returns:
        pd.DataFrame:
            Parsed data as a pandas DataFrame
    """

    # Parse a part with columns description
    line_id = 0
    columns, multiplier, line_id = _parse_columns_info(block, line_id)

    # Parse a part with data lines
    indexes, values = _parse_data_lines(block, line_id)

    # Apply multiplier
    values = (np.vectorize(Decimal)(values) * multiplier).astype(float)

    return indexes, columns, values


class RSMParserParallel(BaseParser):
    """Parser for RSM output files.
    Uses multiprocessing approach with batched data when parsing.
    Works roughly 4-8x faster than RSMParser in rsm.py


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
        """
        Initialize the RSM parser.

        Args:
            *args:
                Variable length argument list passed to BaseParser.
            **kwargs:
                Arbitrary keyword arguments passed to BaseParser.
        """
        super().__init__(*args, **kwargs)

    def _read_line(
        self,
        f,
        line_id: int,
        lines_count: int,
        lstrip: bool = True,
        rstrip: bool = True,
        skip_empty: bool = True,
    ) -> Tuple[str, int]:
        """
        Read and decode a line from file with optional whitespace stripping.

        Args:
            f:
                File object to read from.
            line_id (int):
                Current line number for tracking.
            lines_count (int):
                Total number of lines.
            lstrip (bool):
                Whether to strip leading whitespace.
            rstrip (bool):
                Whether to strip trailing whitespace.

        Returns:
            Tuple[str, int]:
                Decoded line content and incremented line ID.
        """
        while line_id < lines_count:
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
    def _count_lines(filepath: Path) -> int:
        """
        Count the total number of lines in a file.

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
        """
        Check if a line should be skipped during parsing.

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
        """
        Check if a line is a separator line (contains '--').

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
        """
        Check if a line marks the start of a new section.

        Args:
            line (str):
                The line content to check.

        Returns:
            bool:
                True if the line starts a new section, False otherwise.
        """
        return "SUMMARY OF RUN" in line

    @staticmethod
    def _add_duplicate_id_field(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a duplicate ID field to handle duplicate column names in MultiIndex.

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
        """
        Find a file with case-insensitive filename matching.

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

    def _print_dataframe_size(self, df: pd.DataFrame) -> None:
        """
        Log the memory usage of a DataFrame.

        Args:
            df (pd.DataFrame):
                DataFrame to analyze memory usage for.
        """
        df_size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        if self.verbose >= 1:
            logger.info(f"DataFrame size: {df_size_mb:.2f} MB")

    def _parse_blocks(self, blocks: List[List[str]]) -> List[pd.DataFrame]:
        """
        Parses data for all data blocks in a parallel way.

        Args:
            blocks (List[List[str]]):
                List of data blocks.

        Returns:
            List[pd.DataFrame]:
                List of parsed data blocks as pandas DataFrames.
        """

        # Parse blocks in parallel
        with Pool(processes=cpu_count()) as pool:
            results = pool.map(_parse_block, blocks)

        return results

    def _parse(
        self,
        path: Path,
        batch_size: int,
    ) -> pd.DataFrame:
        """
        Parse an RSM file and return a DataFrame with time-series data.

        Args:
            path (Path):
                Path to the RSM file to parse.
            batch_size (int):
                Batch size (number of data block to process in parallel).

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
            lines_count = self._count_lines(case_insensitive_path)
            if self.verbose >= 1:
                logger.info(f"Number of lines: {lines_count}")

            # Empty list to store dataframes
            index = None
            columns = []
            values = []

            with open(case_insensitive_path, "rb") as f:

                line_id = 0
                blocks = []
                block = None

                with tqdm(
                    total=lines_count,
                    desc="Parsing RSM file",
                    unit="lines",
                ) as self._pbar:

                    # Parse until the end of the file
                    while True:

                        # Check if EOF reached
                        if line_id == lines_count:
                            logger.info("EOF reached")

                            # Add the previous data block if it is not empty
                            if block is not None and len(block) > 0:
                                blocks.append(block)
                            block = []

                            # Parse if any data is stored in blocks
                            if len(blocks) > 0:
                                data = self._parse_blocks(blocks=blocks)
                                for i in range(len(data)):
                                    columns.extend(data[i][1])
                                    values.append(data[i][2])
                                    if index is None:
                                        index = data[i][0]
                                del data
                                blocks = []
                            break

                        # Parse until informative line
                        line, line_id = self._read_line(
                            f,
                            line_id,
                            lines_count,
                            lstrip=False,
                            skip_empty=False,
                        )

                        # Check if it is a section start
                        if self._is_section_start(line):

                            # Add the previous data block if it is not empty
                            if block is not None and len(block) > 0:
                                blocks.append(block)
                            block = []

                            # Parse if any data is stored in blocks
                            if len(blocks) == batch_size:
                                logger.info("Max batch size reached")
                                data = self._parse_blocks(blocks=blocks)
                                for i in range(len(data)):
                                    columns.extend(data[i][1])
                                    values.append(data[i][2])
                                    if index is None:
                                        index = data[i][0]
                                del data
                                blocks = []

                        else:

                            # Add a line to a current block
                            if block is not None:
                                block.append(line)

            # Merge all data into a single dataframe
            logger.info("Concatenating values...")
            values = np.hstack(values)
            logger.info("Done")

            logger.info("Creating multiindexed columns...")
            columns = pd.MultiIndex.from_tuples(
                columns, names=["field", "unit", "object", "fipnum"]
            )
            logger.info("Done")

            logger.info("Creating the dataframe...")
            df = pd.DataFrame(index=index, columns=columns, data=values)
            logger.info("Done")

            # Convert index dtype to datetime
            df.index = pd.to_datetime(df.index)

            # Add duplicate id col
            df = self._add_duplicate_id_field(df)

            return df

        else:
            return None

    def read(
        self,
        rel_file_path: Path,
        eval_data_size: bool = False,
        batch_size: int = cpu_count(),
    ) -> Union[pd.DataFrame, None]:
        """
        Read and parse an RSM file.

        Args:
            rel_file_path (Path):
                Relative path to the RSM file within the data directory.
            eval_data_size (bool):
                Whether to eval the size of the resulting dataframe.
                Defaults to False
            batch_size (int):
                Batch size (number of data block to process in parallel).
                Defaults to number of CPU threads.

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
            df = self._parse(path, batch_size=batch_size)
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
