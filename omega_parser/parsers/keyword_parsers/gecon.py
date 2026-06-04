"""Parser for GECON keyword."""

import warnings

warnings.filterwarnings("ignore")


from datetime import datetime
from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger

# pd.set_option("future.no_silent_downcasting", True)


# @profile
class GECONParser(BaseKeywordParser):
    """
    Parser for the GECON (Group Economic limits) keyword.
    """

    _default_values = {
        "group_id": None,
        "oil_bottom": 0,
        "gas_bottom": 0,
        "obv": 0,
        "gas_oil_rate_top": np.nan,
        "water_gas_rate_top": np.nan,
        "constraint_rule_1": "NONE",
        "model_calc_end_flag_1": "NO",
        "max_opened_wells": 0,
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "oil_bottom": "object",
        "gas_bottom": "object",
        "obv": "object",
        "gas_oil_rate_top": "object",
        "water_gas_rate_top": "object",
        "constraint_rule_1": "string[pyarrow]",
        "model_calc_end_flag_1": bool,
        "max_opened_wells": pd.UInt16Dtype(),
    }

    _dtypes2 = {
        "oil_bottom": np.float32,
        "gas_bottom": np.float32,
        "obv": np.float32,
        "gas_oil_rate_top": np.float32,
        "water_gas_rate_top": np.float32,
    }

    def _parse_line(self, line: List[Union[str, None]]) -> List[Any]:
        """
        Parse a single GECON line into structured data.

        Args:
            line (str):
                Raw GECON line to parse.

        Returns:
            List[Any]:
                Parsed GECON data with defaults applied.
        """
        res = list(self._default_values.values())
        for i in range(len(line) - 1):
            res[i] = line[i] if line[i] is None else line[i]

        return res

    @staticmethod
    def _prepare_parsed_line(data: List[Any]) -> List[Any]:
        """
        Prepare parsed line data by converting numeric values to float.

        Args:
            data (List[Any]):
                Raw parsed line data.

        Returns:
            List[Any]:
                Processed line data with numeric conversions.
        """
        for i in range(1, len(data)):
            try:
                data[i] = float(data[i])
            except:
                pass
        return data

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GECON data lines into a structured DataFrame"""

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

        content["model_calc_end_flag_1"] = content["model_calc_end_flag_1"].map(
            {"NO": False, "YES": True}
        )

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
