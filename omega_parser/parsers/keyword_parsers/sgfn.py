"""Parser for SGFN keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class SGFNParser(BaseKeywordParser):
    """
    Parser for the SGFN keyword.

    The SGFN keyword defines relative permeability tables for
    the gas phase in each saturation regions.
    """

    _dtypes = {
        "SG": np.float32,
        "KRG": np.float32,
        "PC": np.float32,
        "SATNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse SGFN data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = []
        region_id = 1
        start_id = 0
        for i in range(len(lines)):
            if self._check_line_is_ending(lines[i], return_flag=True):
                data = pd.DataFrame(
                    data=lines[start_id:i],
                    columns=["SG", "KRG", "PC"],
                )
                data["SATNUM"] = region_id
                content.append(data)
                start_id = i + 1
                region_id += 1

        return pd.concat(content, axis=0, ignore_index=True).astype(self._dtypes)

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
