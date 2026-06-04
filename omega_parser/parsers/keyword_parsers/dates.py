"""Parser for DATES keyword."""

import re
from datetime import datetime
from typing import *

from ...data import ParsedContent, Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class DATESParser(BaseKeywordParser):
    """
    Parser for the DATES keyword.
    """

    @staticmethod
    def transform_date_string(date_str: str, return_str: bool = False) -> str:
        """
        Transform date string from TNavigator format to standardized format.

        Handles date strings in format "DD MMM YYYY HH:MM:SS" or "DD MMM YYYY".
        If time is not specified, defaults to 00:00:00.

        Args:
            date_str (str):
                Date string in format "DD MMM YYYY HH:MM:SS" or "DD MMM YYYY".
            return_str (bool):
                Whether to return string format (unused in current implementation).

        Returns:
            str:
                Transformed date as string in TNavigator format.

        Raises:
            ValueError:
                If input is not a valid date string.

        Examples:
            >>> transform_date_string("09 MAR 2020 15:04:50")
            '09 MAR 2020 15:04:50'

            >>> transform_date_string("09 MAR 2020")
            '09 MAR 2020 00:00:00'
        """

        format = "%d %b %Y %H:%M:%S"

        if not isinstance(date_str, str) or not date_str.strip():
            raise ValueError("Input must be a non-empty string")

        date_str = date_str.strip()

        # Check if time is present (contains colon)
        has_time = ":" in date_str

        if has_time:
            # Format: "09 MAR 2020 15:04:50"
            try:
                dt = datetime.strptime(date_str, format)
            except ValueError:
                msg = f"Cannot parse date string '{date_str}'. Expected format: '{format}'"
                logger.error(msg)
                raise ValueError(msg)
        else:
            # Format: "09 MAR 2020" - add default time 00:00:00
            try:
                dt = datetime.strptime(date_str, "%d %b %Y")
            except ValueError:
                msg = f"Cannot parse date string '{date_str}'. Expected format: 'DD MMM YYYY'"
                logger.error(msg)
                raise ValueError(msg)

        # Return formatted string
        if return_str:
            return dt.strftime(format)
        return dt

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> datetime:
        """
        Parse DATES data lines to extract date information.

        Args:
            lines (List[List[Union[str, None]]]):
                Lines containing DATES data.

        Returns:
            datetime:
                Parsed and transformed date string.
        """
        date_str = " ".join(lines[0][:-1])
        date_str = re.sub(r"s+", " ", date_str)
        return self.transform_date_string(
            date_str=date_str,
            return_str=True,
        )

    def _update(
        self,
        parsed_data: datetime,
        current_data: ParsedContent,
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Updates the timestamp (in this case)"""
        timestamp.update(parsed_data, verbose=self.verbose >= 1)

        # Also assign newly parsed schedule data to this timestamp
        current_data.SCHEDULE[timestamp.timestamp] = current_data.SCHEDULE_tmp.copy()

        # Empty the temporary data
        current_data.SCHEDULE_tmp = {}
