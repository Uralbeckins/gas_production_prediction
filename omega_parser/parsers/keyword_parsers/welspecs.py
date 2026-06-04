"""Parser for WELSPECS keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WELSPECSParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "well_parent": "FIELD",
        "well_I": None,
        "well_J": None,
        "WBHRD": None,
        "well_primary_phase": None,
        "well_r_pen": 0,
        "well_inflow_model": "STD",
        "well_close_event": "SHUT",
        "well_enable_double_flow": "YES",
        "well_pvt_region": 0,
        "well_density_method": "SEG",
        "well_pressure_method": 0,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "well_parent": "string[pyarrow]",
        "well_I": pd.UInt16Dtype(),
        "well_J": pd.UInt16Dtype(),
        "WBHRD": np.float32,
        "well_primary_phase": "string[pyarrow]",
        "well_r_pen": np.float32,
        "well_inflow_model": "string[pyarrow]",
        "well_close_event": "string[pyarrow]",
        "well_enable_double_flow": bool,
        "well_pvt_region": pd.UInt8Dtype(),
        "well_density_method": "string[pyarrow]",
        "well_pressure_method": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WELSPECS data lines into a structured DataFrame"""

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

        content.loc[content["well_parent"].notnull(), "well_parent"] = content.loc[
            content["well_parent"].notnull(), "well_parent"
        ].astype(str)

        content = content.astype(self._dtypes)
        content.set_index(["well_id"], inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
