"""Parser for GCONSUMP keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class GCONSUMPParser(BaseKeywordParser):

    _default_values = {
        "group_id": None,
        "group_consumed_gas_rate": 0,
        "group_imported_gas_rate": 0,
        "GCONSUMP_node_id": None,
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "group_consumed_gas_rate": "object",
        "group_imported_gas_rate": "object",
        "GCONSUMP_node_id": "string[pyarrow]",
    }

    _dtypes2 = {
        "group_consumed_gas_rate": np.float32,
        "group_imported_gas_rate": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GCONSUMP data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = [k[:-1] for k in lines if k != ["/"]]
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

        # for col, dtype in self._dtypes2.items():
        #     try:
        #         content[col] = content[col].astype(dtype)
        #     except:
        #         continue

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
