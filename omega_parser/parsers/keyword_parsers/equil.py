"""Parser for EQUIL keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from ...utils.parser import expand_list
from .base import BaseKeywordParser, logger


# @profile
class EQUILParser(BaseKeywordParser):
    """
    Parser for the EQUIL keyword.
    """

    _default_values = {
        "Ddat": None,
        "Pdat": None,
        "Dwoc_gwc": None,
        "Pwoc_gwc": 0,
        "Dgoc": None,
        "Pgoc": 0,
        "E_RVSD": None,
        "E_RVVD": None,
        "N": -5,
        "INIT_STATE_TYPE": 1,
        "INIT_STATE_FLAG": None,
        "EQLNUM": None,
    }

    _dtypes = {
        "Ddat": np.float32,
        "Pdat": np.float32,
        "Dwoc_gwc": np.float32,
        "Pwoc_gwc": np.float32,
        "Dgoc": np.float32,
        "Pgoc": np.float32,
        "E_RVSD": np.float32,
        "E_RVVD": np.float32,
        "N": np.float32,
        "INIT_STATE_TYPE": pd.UInt8Dtype(),
        "INIT_STATE_FLAG": np.float32,
        "EQLNUM": pd.UInt8Dtype(),
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse EQUIL data lines into a structured DataFrame"""

        content = []
        for region_id in range(len(lines)):
            data = lines[region_id][:-1]
            n_cols = len(data)
            cols = list(self._default_values.keys())
            data = pd.DataFrame(
                data=[data],
                columns=cols[:n_cols],
            )
            data[cols[n_cols:]] = None
            data["EQLNUM"] = region_id
            content.append(data)

        content = pd.concat(content, axis=0, ignore_index=True)

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        content = content.astype(self._dtypes)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template(*args, **kwargs)
