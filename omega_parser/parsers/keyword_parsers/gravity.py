"""Parser for GRAVITY keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class GRAVITYParser(BaseKeywordParser):
    """
    Parser for the GRAVITY keyword.

    The GRAVITY keyword defines water PVT properties as a function of pressure
    """

    _default_values = {
        "oil_density": 45.5,
        "water_relative_density": 1.0,
        "gas_relative_density": 0.7773,
    }

    _dtypes = {
        "oil_density": np.float32,
        "water_relative_density": np.float32,
        "gas_relative_density": np.float32,
        "PVTNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GRAVITY data lines into a structured DataFrame"""

        content = []
        region_id = 0
        start_id = 0
        for i in range(len(lines)):

            flag = False
            if self._check_line_is_ending(lines[i], return_flag=True):
                data = [k for k in lines[start_id:i]]
                flag = True
            elif lines[i][-1] == "/":
                lines[i].pop()
                data = [k for k in lines[start_id : i + 1]]
                flag = True

            if flag:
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

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        content = content.astype(self._dtypes)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
