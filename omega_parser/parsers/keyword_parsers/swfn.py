"""Parser for SWFN keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class SWFNParser(BaseKeywordParser):
    """
    Parser for the SWFN keyword.

    The SWFN keyword defines relative permeability tables for
    the water phase in each saturation regions.
    """

    _dtypes = {
        "SW": np.float32,
        "KRW": np.float32,
        "PC": np.float32,
        "SATNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse SWFN data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = []
        region_id = 1
        start_id = 0
        for i in range(len(lines)):
            if self._check_line_is_ending(lines[i], return_flag=True):
                data = pd.DataFrame(
                    data=lines[start_id:i],
                    columns=["SW", "KRW", "PC"],
                    dtype=float,
                )
                data["SATNUM"] = region_id
                content.append(data)
                start_id = i + 1
                region_id += 1

        return pd.concat(content, axis=0, ignore_index=True).astype(self._dtypes)

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
