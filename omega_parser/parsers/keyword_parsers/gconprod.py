"""Parser for GCONPROD keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class GCONPRODParser(BaseKeywordParser):

    _default_values = {
        "group_id": None,
        "GSTAT": "NONE",
        "GOPR_max": None,
        "GWPR_max": None,
        "GGPR_max": None,
        "GLPR_max": None,
        "GMCTL": "NONE",
        "undefined-g1": None,
        "undefined-g2": None,
        "undefined-g3": None,
        "GOPR_MCTL": None,
        "GGPR_MCTL": None,
        "GLPR_MCTL": None,
        "undefined-g4": None,
        "undefined-g5": None,
        "undefined-g6": None,
        "undefined-g7": None,
        "undefined-g8": None,
        "undefined-g9": None,
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "GSTAT": "string[pyarrow]",
        "GOPR_max": "object",
        "GWPR_max": "object",
        "GGPR_max": "object",
        "GLPR_max": "object",
        "GMCTL": "string[pyarrow]",
        "undefined-g1": "object",
        "undefined-g2": "object",
        "undefined-g3": "object",
        "GOPR_MCTL": "string[pyarrow]",
        "GGPR_MCTL": "string[pyarrow]",
        "GLPR_MCTL": "string[pyarrow]",
        "undefined-g4": "object",
        "undefined-g5": "object",
        "undefined-g6": "object",
        "undefined-g7": "object",
        "undefined-g8": "object",
        "undefined-g9": "object",
    }

    _dtypes2 = {
        "GOPR_max": np.float32,
        "GWPR_max": np.float32,
        "GGPR_max": np.float32,
        "GLPR_max": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GCONPROD data lines into a structured DataFrame"""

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

        for col in ["GOPR_MCTL", "GGPR_MCTL", "GLPR_MCTL"]:
            mask = content[col].isnull()
            content.loc[mask, col] = content.loc[mask, "GMCTL"]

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
