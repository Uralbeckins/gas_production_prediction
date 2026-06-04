"""Parser for BRANPROP keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class BRANPROPParser(BaseKeywordParser):

    _default_values = {
        "child_id": None,
        "parent_id": None,
        "VFP_id": None,
        "ALQ": 0,
    }

    _dtypes = {
        "child_id": "string[pyarrow]",
        "parent_id": "string[pyarrow]",
        "VFP_id": "string[pyarrow]",
        "ALQ": np.float32,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse BRANPROP data lines into a structured DataFrame"""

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
        """Update current data with parsed BRANPROP"""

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
