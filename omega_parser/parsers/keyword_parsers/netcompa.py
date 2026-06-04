"""Parser for NETCOMPA keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class NETCOMPAParser(BaseKeywordParser):

    _default_values = {
        "child_id": None,
        "parent_id": None,
        "compressor_group_id": None,
        "compressor_phase": "GAS",
        "compressor_VFP_id": 0,
        "compressor_ALQ": None,
        "consumed_gas_rate": None,
        "compressor_group_id2": None,
        "compressor_type": None,
        "n_compressions": None,
        "first_compression_ALQ": None,
        "compressors_order": None,
    }

    _dtypes = {
        "child_id": "string[pyarrow]",
        "parent_id": "string[pyarrow]",
        "compressor_group_id": "string[pyarrow]",
        "compressor_phase": "string[pyarrow]",
        "compressor_VFP_id": "string[pyarrow]",
        "compressor_ALQ": np.float32,
        "consumed_gas_rate": np.float32,
        "compressor_group_id2": str,
        "compressor_type": "string[pyarrow]",
        "n_compressions": np.float32,
        "first_compression_ALQ": np.float32,
        "compressors_order": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse NETCOMPA data lines into a structured DataFrame"""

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

        for col in ["child_id", "parent_id"]:
            content[col] = content[col].str.upper()

        content.set_index(["child_id", "parent_id"], inplace=True)

        return content

    def _update(
        self,
        parsed_data: pd.DataFrame,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Update current data with parsed NETCOMPA"""

        if self.config.keyword not in current_data:
            current_data[self.config.keyword] = parsed_data
        else:
            current_data[self.config.keyword] = pd.concat(
                [
                    current_data[self.config.keyword],
                    parsed_data,
                ],
                axis=0,
            )
