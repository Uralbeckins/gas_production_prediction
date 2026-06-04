"""Parser for WECON keyword."""

import warnings

warnings.filterwarnings("ignore")


from datetime import datetime
from typing import *

import numpy as np
import pandas as pd

try:
    pd.set_option("future.no_silent_downcasting", True)
except:
    pass

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class WECONParser(BaseKeywordParser):
    """
    Parser for the WECON (Well Economic limits) keyword.

    The WECON keyword defines economic limits for wells in TNavigator
    simulations, including minimum oil rates, maximum water cuts, and other
    constraints that determine when wells should be shut in or controlled.
    """

    _default_values = {
        "well_id": None,
        "oil_bottom": 0,
        "gas_bottom": 0,
        "obv": 0,
        "gas_oil_rate_top": np.nan,
        "water_gas_rate_top": np.nan,
        "constraint_rule_1": "NONE",
        "model_calc_end_flag_1": "NO",
        "well_id_2": None,
        "constr_value_type": "RATE",
        "obv_2": 0,
        "constraint_rule_2": None,
        "gas_liquid_rate_top": 0,
        "liquid_bottom": 0,
    }

    _dtypes = {
        "well_id": "string[pyarrow]",
        "oil_bottom": "object",
        "gas_bottom": "object",
        "obv": "object",
        "gas_oil_rate_top": "object",
        "water_gas_rate_top": "object",
        "constraint_rule_1": "string[pyarrow]",
        "model_calc_end_flag_1": bool,
        "well_id_2": "string[pyarrow]",
        "constr_value_type": "string[pyarrow]",
        "obv_2": np.float32,
        "constraint_rule_2": "string[pyarrow]",
        "gas_liquid_rate_top": np.float32,
        "liquid_bottom": np.float32,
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
        Parse a single WECON line into structured data.

        Args:
            line (str):
                Raw WECON line to parse.

        Returns:
            List[Any]:
                Parsed WECON data with defaults applied.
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
        """Parse WECON data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])
        content = [k[:-1] for k in lines[:-1]]
        n_cols = max([len(x) for x in content])
        cols = list(self._default_values.keys())
        content = pd.DataFrame(
            data=content,
            columns=cols[:n_cols],
        )
        content[cols[n_cols:]] = None

        # for k in [
        #     "oil_bottom",
        #     "gas_bottom",
        #     "obv",
        #     "gas_oil_rate_top",
        #     "water_gas_rate_top",
        #     "obv_2",
        #     "gas_liquid_rate_top",
        #     "liquid_bottom",
        # ]:
        #     try:
        #         content[k] = content[k].astype(float)
        #     except:
        #         continue

        for k, v in self._default_values.items():
            if v is not None:
                content[k] = content[k].fillna(v)

        mask = content["constraint_rule_2"].isnull()
        content.loc[mask, "constraint_rule_2"] = content.loc[mask, "constraint_rule_1"]

        for col in ["model_calc_end_flag_1"]:
            content[col] = content[col].map({"NO": False, "YES": True})

        content = content.astype(self._dtypes)
        content.set_index(["well_id"], inplace=True)

        # for col, dtype in self._dtypes2.items():
        #     try:
        #         content[col] = content[col].astype(dtype)
        #     except:
        #         continue

        return content

    def _update(self, *args, **kwargs) -> None:
        self._update_template1(*args, **kwargs)
