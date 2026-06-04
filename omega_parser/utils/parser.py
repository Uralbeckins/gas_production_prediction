"""Utilities for parsing"""

import re
from itertools import chain
from typing import List, Tuple, Union

import numpy as np
import pandas as pd

from ..data import ParsedContent
from ..logger import logger
from .constant import ODD_PATTERNS


# @profile
class ParsingUtils:
    """
    Class with all necessary utilities to use when parsing data.
    """

    SEP = "/"
    SPACE_PATTERN = re.compile(r'("[^"]*"|\'[^\']*\')|( {2,})')
    KW_PATTERN = re.compile(r"^[a-zA-Z0-9_]+(?=\s|$)")
    COMMENT_PATTERN = re.compile(r"--+")
    WILDCARD_NUMBER_PATTERN = re.compile(r"^\d+\*$")
    WILDCARD_PLACEHOLDER = None
    _kw_sections = None  # Lazy loaded to avoid circular import
    SECTIONS = list(ParsedContent().model_dump().keys())
    SECTION_END = "END"

    @classmethod
    @property
    def KW_SECTIONS(cls):
        if cls._kw_sections is None:
            from ..parsers.settings import kw_sections

            cls._kw_sections = kw_sections
        return cls._kw_sections

    @staticmethod
    def _replace_extra_spaces(line: str) -> str:
        def replacer(match):
            return match.group(1) if match.group(1) else " "

        return ParsingUtils.SPACE_PATTERN.sub(replacer, line)

    @staticmethod
    def _replace_wildcard_numbers(lst: List[str]) -> List[Union[str, None]]:
        """Replace items like 'N*' with N None values."""
        result = []
        for item in lst:
            if isinstance(item, str) and re.match(
                ParsingUtils.WILDCARD_NUMBER_PATTERN, item
            ):
                count = int(item[:-1])
                result.extend([ParsingUtils.WILDCARD_PLACEHOLDER] * count)
            else:
                result.append(item)
        return result

    @staticmethod
    def _remove_outer_quotes(lst: List[Union[str, None]]) -> List[Union[str, None]]:
        """Remove outer quotes from each item in the list."""
        result = []
        for item in lst:
            if item is None:
                result.append(item)
            elif isinstance(item, str) and len(item) >= 2:
                if (item.startswith('"') and item.endswith('"')) or (
                    item.startswith("'") and item.endswith("'")
                ):
                    result.append(item[1:-1])
                else:
                    result.append(item)
            else:
                result.append(item)
        return result

    def clean_init(self, line: str) -> str:

        # Remove leading and trailing spaces
        return line.strip()

    def clean(self, line: str) -> str:

        # Remove leading and trailing spaces
        line = line.strip()

        # # Remove comments (OLD version, poorly handles -- inside quotes)
        # line = re.split(ParsingUtils.COMMENT_PATTERN, line)[0].strip()

        # Remove comments (-- pattern) but only outside of quotes
        result = ""
        in_quotes = False
        quote_char = None
        i = 0

        while i < len(line):
            char = line[i]

            if not in_quotes:
                if char in ['"', "'"]:
                    in_quotes = True
                    quote_char = char
                    result += char
                elif char == "-" and i + 1 < len(line) and line[i + 1] == "-":
                    # Found comment start outside quotes, stop processing
                    break
                else:
                    result += char
            else:
                result += char
                if char == quote_char:
                    in_quotes = False
                    quote_char = None

            i += 1

        line = result.strip()

        # # Remove content to the right of the first separator symbol (e.g. some comment)
        # line = re.sub(r"^(.*?/).*", r"\1", line, flags=re.MULTILINE)

        # Remove content to the right of the last separator symbol (e.g. some comment)
        line = re.sub(r"(.*/).*$", r"\1", line)

        # Remove extra spaces with a single one (spaces within quotes are not modified)
        line = self._replace_extra_spaces(line)

        # Remove leading and trailing spaces
        line = line.strip()

        # If there is a trailing ending character, than add a whitespace before it (if not exists)
        if len(line) > 1 and line[-1] == ParsingUtils.SEP and line[-2] != " ":
            line = line[:-1] + " " + ParsingUtils.SEP

        # Remove leading and trailing spaces
        line = line.strip()

        # Remove odd patterns
        for pattern in ODD_PATTERNS:
            line = line.replace(pattern, "")

        return line

    def split(self, line: str) -> List[Union[str, None]]:

        # Split line by whitespaces, respecting quotes
        data = []
        current_token = ""
        in_quotes = False
        quote_char = None

        i = 0
        while i < len(line):
            char = line[i]

            if not in_quotes:
                if char in ['"', "'"]:
                    in_quotes = True
                    quote_char = char
                    current_token += char
                elif char.isspace():
                    if current_token:
                        data.append(current_token)
                        current_token = ""
                else:
                    current_token += char
            else:
                current_token += char
                if char == quote_char:
                    in_quotes = False
                    quote_char = None

            i += 1

        # Add the last token if any
        if current_token:
            data.append(current_token)

        # # Check if there is a separator symbol at the end
        # is_end = False
        # if data[-1] == "/":
        #     is_end = True
        #     data.pop()

        # Replace outer quotes for each item (if exist)
        data = self._remove_outer_quotes(data)

        # Replace wildcard numbers
        data = self._replace_wildcard_numbers(data)

        return data

    @staticmethod
    def _is_get_keyword(
        line: str, remove_kw: bool = True
    ) -> Tuple[str, Union[str, None]]:
        match = re.match(ParsingUtils.KW_PATTERN, line)
        if match:
            candidate = match[0].upper()

            # Check for common keywords
            if candidate in ParsingUtils.KW_SECTIONS:

                # Remove the kw from the line
                if remove_kw:
                    line = re.sub(ParsingUtils.KW_PATTERN, "", line).strip()

                return line, candidate

            # Special check for ARR... keywords
            elif candidate.startswith("ARR"):

                # Remove the kw from the line
                if remove_kw:
                    line = re.sub(ParsingUtils.KW_PATTERN, "", line).strip()

                return line, candidate

        return line, None

    @staticmethod
    def _is_get_section(line: str) -> Union[str, None]:
        for section in ParsingUtils.SECTIONS:
            if line == section:
                return section
        return None

    @staticmethod
    def _is_section_end(line: str) -> bool:
        return line == ParsingUtils.SECTION_END

    @staticmethod
    def skip_line(line: str) -> bool:
        return len(line) == 0


def parse_zcorn(data: np.ndarray, NX: int, NY: int, NZ: int) -> np.ndarray:
    """
    Transforms input list of ZCORN values
    into a list where an item with index i = NX*NY*(z - 1) + NX * (y - 1) + (x - 1)
    would contain ZCORN values for block (x, y, z)

    Args:
        data (np.ndarray):
            ZCORN values
        NX (int):
            Number of blocks along X-axis
        NY (int):
            Number of blocks along Y-axis
        NZ (int):
            Number of blocks along Z-axis

    Raises:
        ValueError:
            If the number of values in the data is not equal to expected value
            of 8 * NX * NY * NZ

    Returns:
        np.ndarray:
            Transformed data
    """
    total_values = 8 * NX * NY * NZ
    if len(data) != total_values:
        msg = f"Expected to have {total_values} values in the data, got {len(data)}"
        logger.error(msg)
        raise ValueError(msg)

    blocks = [None for _ in range(NX * NY * NZ)]

    idx = 0

    for k in range(NZ):
        top_layer = []
        for _ in range(2 * NY):
            line_data = data[idx : idx + 2 * NX]
            idx += 2 * NX
            top_layer.append(line_data)

        bottom_layer = []
        for _ in range(2 * NY):
            line_data = data[idx : idx + 2 * NX]
            idx += 2 * NX
            bottom_layer.append(line_data)

        for j in range(NY):
            for i in range(NX):

                index = NX * NY * k + NX * j + i
                blocks[index] = [
                    top_layer[2 * j][2 * i],
                    top_layer[2 * j][2 * i + 1],
                    top_layer[2 * j + 1][2 * i],
                    top_layer[2 * j + 1][2 * i + 1],
                    bottom_layer[2 * j][2 * i],
                    bottom_layer[2 * j][2 * i + 1],
                    bottom_layer[2 * j + 1][2 * i],
                    bottom_layer[2 * j + 1][2 * i + 1],
                ]

    return np.array(blocks, dtype=np.float32)


def parse_coord(data: np.ndarray, NX: int, NY: int, NZ: int) -> pd.DataFrame:
    """
    Transforms input list of COORD values
    into DataFrame where an item with index i = NX * (J - 1) + (I - 1)
    would contain COORD values for blocks with I, J coords

    Args:
        data (np.ndarray):
            COORD values
        NX (int):
            Number of blocks along X-axis
        NY (int):
            Number of blocks along Y-axis
        NZ (int):
            Number of blocks along Z-axis

    Returns:
        pd.DataFrame:
            Transformed data
    """
    df = pd.DataFrame()
    df["lines"] = data

    perf_IJ = []
    for i in range(NY + 1):
        for j in range(NX + 1):
            if (i % NY == 0) and (j % NX == 0):
                perf_IJ.extend([[(max(j - 1, 0), max(i - 1, 0))]] * 6)
            elif (i % NY == 0) and (j % NX != 0):
                perf_IJ.extend([[(j - 1, max(i - 1, 0)), (j, max(i - 1, 0))]] * 6)
            elif (i % NY != 0) and (j % NX == 0):
                perf_IJ.extend([[(max(j - 1, 0), i - 1), (max(j - 1, 0), i)]] * 6)
            elif (i % NY != 0) and (j % NX != 0):
                perf_IJ.extend([[(j - 1, i - 1), (j, i - 1), (j - 1, i), (j, i)]] * 6)
    df["IJ"] = perf_IJ
    df = df.explode(column="IJ")
    df[["I", "J"]] = df["IJ"].tolist()
    df["I"] += 1
    df["J"] += 1
    del df["IJ"]
    cols = [
        "x000",
        "y000",
        "z000",
        "x001",
        "y001",
        "z001",
        "x100",
        "y100",
        "z100",
        "x101",
        "y101",
        "z101",
        "x010",
        "y010",
        "z010",
        "x011",
        "y011",
        "z011",
        "x110",
        "y110",
        "z110",
        "x111",
        "y111",
        "z111",
    ]
    df = df.groupby(["I", "J"]).agg(list)
    df[cols] = df["lines"].tolist()
    del df["lines"]
    df.reset_index(inplace=True)
    df[cols] = df[cols].astype(np.float32)
    df[["I", "J"]] = df[["I", "J"]].astype(np.uint16)
    return df


def expand_list(input_list: List[str]) -> List[str]:
    """
    Utility function to handle values like '3*0.05'
    and repeat them:

    input = ['12', '14.3', '24.55', '3*0.05', '45', '4*12']
    output = ['12', '14.3', '24.55', '0.05', '0.05', '0.05', '45', '12', '12', '12', '12']

    Args:
        input_list (List[str]):
            List to expand

    Returns:
        List[str]:
            Expanded list.
    """
    return list(
        chain.from_iterable(
            (
                [item.split("*", 1)[1]] * int(item.split("*", 1)[0])
                if "*" in item
                else [item]
            )
            for item in input_list
        )
    )
