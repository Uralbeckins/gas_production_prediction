"""Parser for MAPAXES keyword."""

import re
from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class MAPAXESParser(BaseKeywordParser):
    """
    Parser for the MAPAXES keyword.
    """

    _dtype = np.float32

    def _parse_data(self, lines: List[str]) -> Dict[str, np.ndarray]:

        data = re.sub(r"\s+", " ", " ".join(lines)).strip().split()

        index = len(data)
        if "/" in data:
            index = data.index("/")

        data = {"values": np.array(data[:index], dtype=self._dtype)}

        return data

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
