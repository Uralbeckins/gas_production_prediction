"""Parser for VFPCHK keyword."""

from typing import *

import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class VFPCHKParser(BaseKeywordParser):

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> float:
        """Parse VFPCHK data"""

        if len(lines[0]) == 1:
            return 1e10
        return float(lines[0][0])

    def _update(
        self,
        parsed_data: float,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Update current data with parsed VFPCHK"""

        current_data[self.config.keyword] = parsed_data
