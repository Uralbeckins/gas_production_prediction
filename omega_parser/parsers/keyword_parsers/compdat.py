"""Parser for COMPDAT keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class COMPDATParser(BaseKeywordParser):

    _default_values = {
        "well_id": None,
        "I": None,
        "J": None,
        "K": 1,
        "K_end": None,
        "CSTAT": "OPEN",
        "SATNUM": None,
        "CTFAC": None,
        "CDIAM": 0.3048,
        "CEKH": None,
        "CSKIN": 0,
        "CDFAC": None,
        "well_orientation": "Z",
        "CEFR": None,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "I": pd.UInt16Dtype(),
        "J": pd.UInt16Dtype(),
        "K": pd.UInt16Dtype(),
        "K_end": pd.UInt16Dtype(),
        "CSTAT": "string[pyarrow]",
        "SATNUM": pd.UInt8Dtype(),
        "CTFAC": np.float32,
        "CDIAM": np.float32,
        "CEKH": np.float32,
        "CSKIN": np.float32,
        "CDFAC": np.float32,
        "well_orientation": "string[pyarrow]",
        "CEFR": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse COMPDAT data lines into a structured DataFrame"""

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
        self._update_template2(*args, **kwargs)
