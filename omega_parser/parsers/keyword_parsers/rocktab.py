"""Parser for ROCKTAB keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class ROCKTABParser(BaseKeywordParser):
    """
    Parser for the ROCKTAB keyword.
    """

    COLUMNS: List[str] = ["EFF_PRES", "MULT_PORO", "MULT_PERM", "PERMY", "PERMZ"]

    _dtypes = {
        "EFF_PRES": np.float32,
        "MULT_PORO": np.float32,
        "MULT_PERM": np.float32,
        "PERMY": np.float32,
        "PERMZ": np.float32,
        "ROCKNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse ROCKTAB data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = []
        region_id = 1
        start_id = 0
        for i in range(len(lines)):
            if self._check_line_is_ending(lines[i], return_flag=True):
                data = pd.DataFrame(
                    data=list(
                        map(
                            lambda lst: lst + [None] * (len(self.COLUMNS) - len(lst)),
                            lines[start_id:i],
                        )
                    ),
                    columns=self.COLUMNS,
                    dtype=float,
                )
                data["ROCKNUM"] = region_id
                content.append(data)
                start_id = i + 1
                region_id += 1

        return pd.concat(content, axis=0, ignore_index=True).astype(self._dtypes)

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
