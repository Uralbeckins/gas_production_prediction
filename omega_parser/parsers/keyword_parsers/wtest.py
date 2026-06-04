"""Parser for WTEST keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WTESTParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "well_check_interval": None,
        "well_close_cond": None,
        "n_checks": 0,
        "well_opening_time": 0,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "well_check_interval": np.float32,
        "well_close_cond": "string[pyarrow]",
        "n_checks": pd.UInt16Dtype(),
        "well_opening_time": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WTEST data lines into a structured DataFrame"""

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
        content.set_index(["well_id"], inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
