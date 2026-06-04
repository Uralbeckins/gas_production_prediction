"""Parser for NODEPROP keyword."""

from typing import *

import numpy as np
import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class NODEPROPParser(BaseKeywordParser):

    _default_values = {
        "group_id": None,
        "PRES": None,
        "node_fitting_flag": "NO",
        "alq_flag": "NO",
        "node_fitting_group_id": None,
        "group_id_for_source_or_sink_node": None,
        "network_type": "PROD",
    }

    _dtypes = {
        "group_id": "string[pyarrow]",
        "PRES": np.float32,
        "node_fitting_flag": bool,
        "alq_flag": bool,
        "node_fitting_group_id": "string[pyarrow]",
        "group_id_for_source_or_sink_node": "string[pyarrow]",
        "network_type": "string[pyarrow]",
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse NODEPROP data lines into a structured DataFrame"""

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

        for col in ["node_fitting_flag", "alq_flag"]:
            content[col] = content[col].map({"YES": True, "NO": False})

        for col in ["node_fitting_group_id", "group_id_for_source_or_sink_node"]:
            content[col] = content[col].fillna(content["group_id"])

        content = content.astype(self._dtypes)
        content["group_id"] = content["group_id"].str.upper()
        content.set_index(["group_id"], inplace=True)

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
        """Update current data with parsed NODEPROP"""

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
