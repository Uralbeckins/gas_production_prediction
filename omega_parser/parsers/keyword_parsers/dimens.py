"""Parser for DIMENS keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class DIMENSParser(BaseKeywordParser):
    """
    Parser for the DIMENS keyword.

    The DIMENS keyword defines the number of blocks along X, Y and Z
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Dict[str, int]:
        """Parse DIMENS data lines into a dict"""

        return {
            "NX": int(lines[0][0]),
            "NY": int(lines[0][1]),
            "NZ": int(lines[0][2]),
        }

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
