"""Parser for WPIMULT keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WPIMULTParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "WPIMULT": 1,
        "I": None,
        "J": None,
        "K": None,
        "COMPLUMP_start": None,
        "COMPLUMP_end": None,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "WPIMULT": "object",
        "I": pd.UInt16Dtype(),
        "J": pd.UInt16Dtype(),
        "K": pd.UInt16Dtype(),
        "COMPLUMP_start": pd.UInt16Dtype(),
        "COMPLUMP_end": pd.UInt16Dtype(),
    }

    _dtypes2 = {
        "WPIMULT": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WPIMULT data lines into a structured DataFrame"""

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

        # for col, dtype in self._dtypes2.items():
        #     try:
        #         content[col] = content[col].astype(dtype)
        #     except:
        #         continue

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template2(*args, **kwargs)
