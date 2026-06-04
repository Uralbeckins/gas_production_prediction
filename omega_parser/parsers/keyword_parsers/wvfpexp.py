"""Parser for WVFPEXP keyword."""

from typing import *

import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WVFPEXPParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "WVFPEXP": "IMP",
        "well_closing_flag": "NO",
        "well_control_shift_flag": "NO",
        "well_vfp_extr_method": "WG",
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "WVFPEXP": "string[pyarrow]",
        "well_closing_flag": bool,
        "well_control_shift_flag": "string[pyarrow]",
        "well_vfp_extr_method": "string[pyarrow]",
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse WVFPEXP data lines into a structured DataFrame"""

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

        for col in ["well_closing_flag"]:
            content[col] = content[col].map({"YES": True, "NO": False})

        content = content.astype(self._dtypes)
        content.set_index(["well_id"], inplace=True)

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
