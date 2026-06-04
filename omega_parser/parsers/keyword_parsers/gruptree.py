"""Parser for GRUPTREE keyword."""

from typing import *

import pandas as pd

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class GRUPTREEParser(BaseKeywordParser):
    """
    Parser for the GRUPTREE keyword.
    """

    _dtype = "string[pyarrow]"

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> pd.DataFrame:
        """Parse GRUPTREE data lines into a structured DataFrame"""

        self._check_line_is_ending(lines[-1])

        content = pd.DataFrame(
            data=lines[:-1],
            columns=["child_id", "parent_id", "tmp"],
        )
        del content["tmp"]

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
        """Update current data with parsed GRUPTREE hierarchy"""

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
