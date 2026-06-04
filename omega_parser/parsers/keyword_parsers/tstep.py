"""Parser for TSTEP keyword."""

from datetime import timedelta
from typing import *

from ...data import ParsedContent, Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class TSTEPParser(BaseKeywordParser):
    """
    Parser for the TSTEP keyword.

    The TSTEP keyword defines time step sizes for simulation
    runs, specifying the number of days to advance the simulation time
    between report steps.
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> int:
        """
        Parse TSTEP data to extract time step value.

        Args:
            lines (List[List[Union[str, None]]]):
                Lines containing TSTEP data.

        Returns:
            int:
                Number of days for the time step.
        """
        return int(lines[0][0])

    def _update(
        self,
        parsed_data: int,
        current_data: ParsedContent,
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Updates the timestamp"""
        timestamp.update(parsed_data, verbose=self.verbose >= 1)

        # Also assign newly parsed schedule data to this timestamp
        current_data.SCHEDULE[timestamp.timestamp] = current_data.SCHEDULE_tmp.copy()

        # Empty the temporary data
        current_data.SCHEDULE_tmp = {}
