"""Parser for PVDG keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class PVDGParser(BaseKeywordParser):
    """
    Parser for the PVDG (Pressure-Volume-Density Gas) keyword.

    The PVDG keyword defines gas PVT properties as a function of pressure,
    including gas formation volume factor and viscosity data for reservoir
    simulation calculations.
    """

    _dtypes = {
        "PRES": np.float32,
        "BG": np.float32,
        "VISC": np.float32,
        "PVTNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse PVDG data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = []
        region_id = 1
        start_id = 0
        for i in range(len(lines)):
            if self._check_line_is_ending(lines[i], return_flag=True):
                data = pd.DataFrame(
                    data=lines[start_id:i],
                    columns=["PRES", "BG", "VISC"],
                    dtype=float,
                )
                data["PVTNUM"] = region_id
                content.append(data)
                start_id = i + 1
                region_id += 1

        return pd.concat(content, axis=0, ignore_index=True).astype(self._dtypes)

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
