"""Parser for COMPOFF keyword."""

from typing import *

import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class COMPOFFParser(BaseKeywordParser):

    _default_values = {"COMPOFF": False}
    _dtypes = {"group_id": "string[pyarrow]", "COMPOFF": bool}

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse COMPOFF data"""

        content = pd.DataFrame({"group_id": ["*"], "COMPOFF": [True]})
        content = content.astype(self._dtypes)
        content.set_index(["group_id"], inplace=True)

        return content

    def _update(
        self,
        parsed_data: bool,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Update current data with parsed COMPOFF"""

        current_data[self.config.keyword] = parsed_data
