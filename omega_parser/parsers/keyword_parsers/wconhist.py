"""Parser for WCONHIST keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WCONHISTParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "WSTAT": "OPEN",
        "WMCTL": None,
        "WOPR_hist": None,
        "WWPR_hist": None,
        "WGPR_hist": None,
        "VFP_id": 0,
        "ALQ": 0,
        "THP_hist": 0,
        "BHP_hist": 0,
        "WfgPR_hist": 0,
        "WwflhPR_hist": 0,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "WSTAT": "string[pyarrow]",
        "WMCTL": "string[pyarrow]",
        "WOPR_hist": np.float32,
        "WWPR_hist": np.float32,
        "WGPR_hist": np.float32,
        "VFP_id": "string[pyarrow]",
        "ALQ": "object",
        "THP_hist": np.float32,
        "BHP_hist": np.float32,
        "WfgPR_hist": np.float32,
        "WwflhPR_hist": np.float32,
    }

    _dtypes2 = {
        "ALQ": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WCONHIST data lines into a structured DataFrame"""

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
