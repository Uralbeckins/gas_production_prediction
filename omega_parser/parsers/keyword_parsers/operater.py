"""Parser for OPERATER keyword."""

import re
from typing import *

import numpy as np

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger

OPERATERS = {
    "MULTA": lambda a, b: lambda R, X: a * X + b,
    "POLY": lambda a, b: lambda R, X: R + a * X**b,
    "SLOG": lambda a, b: lambda R, X: 10 ** (a + b * X),
    "LOG10": lambda a, b: lambda R, X: np.log10(X),
    "LOGE": lambda a, b: lambda R, X: np.log(X),
    "INV": lambda a, b: lambda R, X: 1 / X,
    "MULTX": lambda a, b: lambda R, X: a * X,
    "ADDX": lambda a, b: lambda R, X: a + X,
    "COPY": lambda a, b: lambda R, X: X,
    "MAXLIM": lambda a, b: lambda R, X: X.clip(None, a),
    "MINLIM": lambda a, b: lambda R, X: X.clip(a, None),
    "MULTP": lambda a, b: lambda R, X: a * X**b,
    "ABS": lambda a, b: lambda R, X: np.abs(X),
    "MULTIPLY": lambda a, b: lambda R, X: R * X,
}


# @profile
class OPERATERParser(BaseKeywordParser):
    """
    Parser for the OPERATER keyword.
    """

    def _parse_data(
        self, lines: List[List[Union[str, None]]]
    ) -> Dict[Tuple[str, int], List[Tuple]]:

        self._check_line_is_ending(lines[-1])

        data = {}
        for line in lines[:-1]:
            if line[-1] != "/":
                msg = f"End symbol / not found at the end of OPERNUM line {line}"
                logger.error(msg)
                raise ParsingError(msg)
            line = line[:-1]
            key = (line[0], int(line[1]))
            operater = line[2]
            arg = line[3]
            a = None if len(line) < 5 else float(line[4])
            b = None if len(line) < 6 else float(line[5])
            if operater not in OPERATERS:
                msg = f"OPERATER {operater} is not defined"
                logger.error(msg)
                raise KeyError(msg)

            if key not in data:
                data[key] = []

            data[key].append((operater, arg, a, b))

        return data

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
