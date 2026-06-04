"""Parser for NWATREM keyword."""

import math
from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class NWATREMParser(BaseKeywordParser):

    _default_values = {
        "group_id": None,
        "max_watrem_rate": math.exp(1) ** 20,
        "max_watrem_ratio": 1,
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "max_watrem_rate": np.float32,
        "max_watrem_ratio": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse NWATREM data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = [k[:-1] for k in lines[:-1]]
        n_cols = max([len(x) for x in content])
        cols = list(self._default_values.keys())
        content = pd.DataFrame(
            data=content,
            columns=cols[:n_cols],
        )
        content[cols[n_cols:]] = None

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        content = content.astype(self._dtypes)
        content["group_id"] = content["group_id"].str.upper()
        content.set_index(["group_id"], inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
