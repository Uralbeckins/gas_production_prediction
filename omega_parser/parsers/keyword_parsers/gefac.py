"""Parser for GEFAC keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class GEFACParser(BaseKeywordParser):

    _default_values = {
        "group_id": None,
        "GEFF": 1,
        "network_flag": "YES",
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "GEFF": np.float32,
        "network_flag": bool,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GEFAC data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = [k[:-1] for k in lines[:-1]]
        n_cols = max([len(x) for x in content])
        cols = list(self._default_values.keys())
        content = pd.DataFrame(
            data=content,
            columns=cols[:n_cols],
        )
        content[cols[n_cols:]] = None

        content["GEFF"] = content["GEFF"].astype(float)
        content["network_flag"] = content["network_flag"].map(
            {"YES": True, "NO": False}
        )

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        content = content.astype(self._dtypes)
        content = content.loc[content["group_id"].notnull()]
        content["group_id"] = content["group_id"].str.upper()
        content.set_index(["group_id"], inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
