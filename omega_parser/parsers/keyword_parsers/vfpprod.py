"""Parser for VFPPROD keyword."""

import re
from typing import *

import numpy as np

from ...data import Timestamp, VFPTable, VFPTables
from ...errors import *
from ...utils.common import convert_numpy_to_list
from .base import BaseKeywordParser, logger


# @profile
class VFPPRODParser(BaseKeywordParser):
    """
    Parser for the VFPPROD (Vertical Flow Performance Production) keyword.

    The VFPPROD keyword defines production well performance tables that
    relate bottom hole pressure to flow rates, water fraction, gas fraction,
    tubing head pressure, and artificial lift quantity for production wells.
    """

    @staticmethod
    def _parse_numeric_line(line: str) -> np.ndarray:
        """
        Parse a line containing numeric values into a numpy array.

        Args:
            line (str):
                Line containing space-separated numeric values.

        Returns:
            np.ndarray:
                Array of parsed numeric values.
        """
        return np.array(list(map(float, line.split())))

    @staticmethod
    def _prepare_data(lines: List[List[Union[str, None]]]) -> List[str]:
        """
        Prepare VFPPROD data lines for parsing.

        Args:
            lines (List[List[Union[str, None]]]):
                Raw lines from VFPPROD section.

        Returns:
            List[str]:
                Prepared lines ready for parsing.
        """
        lines = [" ".join(line) for line in lines]
        lines = re.sub(r"s+", " ", " ".join(lines))
        lines = [line.lstrip().rstrip() for line in lines.split("/")]
        return lines

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> VFPTable:
        """
        Parse VFPPROD table data into structured format.

        Args:
            lines (List[List[Union[str, None]]]):
                Lines containing VFPPROD table definition.

        Returns:
            VFPTable:
                Parsed VFPPROD data.
        """

        lines[0] = ["None" if len(k.strip()) == 0 else k for k in lines[0]]
        lines = self._prepare_data(lines)

        return VFPTable.from_lines(lines=lines)

    def _update(
        self,
        parsed_data: VFPTable,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """
        Update current data with parsed VFPPROD table.

        Args:
            parsed_data (VFPTable):
                Tuple containing parsed VFPPROD data.
            current_data (Dict[str, Any]):
                Current data container to update.
            keywords_order (List[Tuple[str, str, int]]):
                List of the keywords with the corresponding sections in
                the order of occurrence
            section (str):
                The section where this keyword was found.
            keyword (str):
                Ignored
            timestamp (Timestamp):
                Current timestamp context.
        """

        if self.config.keyword not in current_data:
            current_data[self.config.keyword] = VFPTables()

        current_data[self.config.keyword].update(parsed_data)
