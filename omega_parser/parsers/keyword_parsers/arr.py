"""Parser for ARR keyword."""

import re
from collections import Counter
from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger


# @profile
class ARRParser(BaseKeywordParser):
    """
    Parser for the ARR keyword.
    """

    _dtype = np.float32

    def _parse_data(self, lines: List[str]) -> Dict[str, np.ndarray]:

        data = re.sub(r"\s+", " ", " ".join(lines)).strip().split()

        index = len(data)
        if "/" in data:
            index = data.index("/")

        data = data[:index]

        data = expand_list(data)

        data = {"values": np.array(data, dtype=self._dtype)}

        return data

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
