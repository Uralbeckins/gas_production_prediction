"""Parser for PVTW keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class PVTWParser(BaseKeywordParser):
    """
    Parser for the PVTW keyword.

    The PVTW keyword defines water PVT properties as a function of pressure
    """

    _default_values = {
        "PRES": 1.01325,
        "BW": 1,
        "CW": 0,
        "VISC": 0.5,
        "CV": 0,
    }

    _dtypes = {
        "PRES": np.float32,
        "BW": np.float32,
        "CW": np.float32,
        "VISC": np.float32,
        "CV": np.float32,
        "PVTNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse PVTW data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = []
        region_id = 1
        start_id = 0
        for i in range(len(lines)):
            if self._check_line_is_ending(lines[i], return_flag=True):

                data = [k for k in lines[start_id:i]]
                n_cols = max([len(x) for x in data])
                cols = list(self._default_values.keys())
                data = pd.DataFrame(
                    data=data,
                    columns=cols[:n_cols],
                )
                data[cols[n_cols:]] = None
                data["PVTNUM"] = region_id
                content.append(data)
                start_id = i + 1
                region_id += 1

        content = pd.concat(content, axis=0, ignore_index=True)

        if content["PRES"].isnull().sum() > 0:
            msg = "PRES column can not have missing data"
            logger.error(msg)
            raise ContextError(msg)

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        content = content.astype(self._dtypes)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
