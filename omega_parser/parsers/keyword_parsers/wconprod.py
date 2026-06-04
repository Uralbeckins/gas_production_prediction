"""Parser for WCONPROD keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WCONPRODParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "WSTAT": "OPEN",
        "WMCTL": None,
        "WOPR_max": None,
        "WWPR_max": None,
        "WGPR_max": None,
        "WLPR_max": None,
        "WFPR_max": None,
        "BHP_min": 1.03125,
        "THP_min": 0,
        "VFP_id": 0,
        "ALQ": 0,
        "undefined-1": None,
        "undefined-2": None,
        "undefined-3": None,
        "undefined-4": None,
        "undefined-5": None,
        "undefined-6": None,
        "undefined-7": None,
        "undefined-8": None,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "WSTAT": "string[pyarrow]",
        "WMCTL": "string[pyarrow]",
        "WOPR_max": "object",
        "WWPR_max": "object",
        "WGPR_max": "object",
        "WLPR_max": "object",
        "WFPR_max": "object",
        "BHP_min": "object",
        "THP_min": "object",
        "VFP_id": "string[pyarrow]",
        "ALQ": "object",
        "undefined-1": "object",
        "undefined-2": "object",
        "undefined-3": "object",
        "undefined-4": "object",
        "undefined-5": "object",
        "undefined-6": "object",
        "undefined-7": "object",
        "undefined-8": "object",
    }

    _dtypes2 = {
        "WOPR_max": np.float32,
        "WWPR_max": np.float32,
        "WGPR_max": np.float32,
        "WLPR_max": np.float32,
        "WFPR_max": np.float32,
        "BHP_min": np.float32,
        "THP_min": np.float32,
        "ALQ": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WCONPROD data lines into a structured DataFrame"""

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

        cols_to_drop = [c for c in content.columns if "undefined" in c]
        content.drop(columns=cols_to_drop, inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
