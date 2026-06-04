"""Parser for ARITHMETIC keyword."""

import re
from typing import *

import numpy as np

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger


# @profile
class ARITHMETICParser(BaseKeywordParser):
    """
    Parser for the ARITHMETIC keyword.
    """

    def _parse_data(
        self,
        lines: List[str],
    ) -> List[str]:

        expressions = []
        expression = ""
        for line in lines:
            line = line.strip()
            if (len(line) > 0) and (line != "/"):
                expression += line
                if not line.endswith("\\"):
                    expressions.append(expression)
                    expression = ""

        if len(expression) > 0:
            expressions.append(expression)

        return expressions

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
