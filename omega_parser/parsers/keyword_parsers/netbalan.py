"""Parser for NETBALAN keyword."""

from typing import *

import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class NETBALANParser(BaseKeywordParser):

    _default_values = {
        "netbalance_interval": None,
        "netbalance_node_pressure_convergence_error": 0.1,
        "netbalance_maxiter": 20,
        "netbalance_fitting_pressure_convergence_error": 0.01,
    }

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Dict[str, Any]:
        """Parse NETBALAN data"""

        values = [k[:-1] for k in lines][0]

        content = self._default_values.copy()
        for i, key in enumerate(list(content.keys())):
            content[key] = values[i]

        return content

    def _update(
        self,
        parsed_data: Dict[str, Any],
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Update current data with parsed NETBALAN"""
        current_data[self.config.keyword] = parsed_data
