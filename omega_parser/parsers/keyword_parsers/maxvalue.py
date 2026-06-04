"""Parser for MAXVALUE keyword."""

import re
from typing import *

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger


# @profile
class MAXVALUEParser(BaseKeywordParser):
    """
    Parser for the MAXVALUE keyword.
    """

    def _parse_data(
        self, lines: List[List[Union[str, None]]]
    ) -> Dict[str, Dict[str, Union[float, None]]]:

        self._check_line_is_ending(lines[-1])

        data = {}
        for line in lines[:-1]:
            if line[-1] == "/":
                line.pop()
            data[line[0]] = {
                "value": float(line[1]),
                "min_I": float(line[2]) if len(line) >= 3 else None,
                "max_I": float(line[3]) if len(line) >= 4 else None,
                "min_J": float(line[4]) if len(line) >= 5 else None,
                "max_J": float(line[5]) if len(line) >= 6 else None,
                "min_K": float(line[6]) if len(line) >= 7 else None,
                "max_K": float(line[7]) if len(line) >= 8 else None,
            }

        return data

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
