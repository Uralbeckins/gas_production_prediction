"""Parser for COPY keyword."""

import re
from typing import *

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger


# @profile
class COPYParser(BaseKeywordParser):
    """
    Parser for the COPY keyword.
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Dict[str, str]:

        self._check_line_is_ending(lines[-1])

        data = {}
        for line in lines[:-1]:
            data[line[1]] = line[0]

        return data

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
