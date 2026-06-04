"""Parser for UDQ keyword."""

import re
from typing import *

from ...data import Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class UDQParser(BaseKeywordParser):
    """
    Parser for the UDQ (User Defined Quantities) keyword.

    The UDQ keyword allows definition of custom variables and calculations
    within TNavigator simulation files. This parser handles ASSIGN,
    DEFINE, and UNITS operations for user-defined quantities.
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Dict[str, Any]:
        """
        Parse UDQ data lines into structured format.

        Args:
            lines (List[List[Union[str, None]]]):
                List of lines containing UDQ definitions.

        Returns:
            Dict[str, Any]:
                Parsed UDQ data containing udq definitions, units, and parameters.

        Raises:
            ParsingError:
                If UDQ syntax is invalid or malformed.
        """

        self._check_line_is_ending(lines[-1])

        content = {
            "udq": {},
            "units": {},
            "parameters": {},
        }
        for data in lines[:-1]:
            if data[0] == "ASSIGN":
                data = data[:-1]
                if len(data) not in [3, 4]:
                    msg = f'Expected to have 3 or 4 words for ASSIGN keyword, got {len(data)} for: "{data}"'
                    logger.error(msg)
                    raise ParsingError(msg)
                var = data[1]
                if len(data) == 3:
                    value = float(data[2])
                    if var not in content["parameters"]:
                        content["parameters"][var] = value
                elif len(data) == 4:
                    obj = data[2]
                    value = float(data[3])
                    if var not in content["parameters"]:
                        content["parameters"][var] = {}
                    if obj not in content["parameters"][var]:
                        content["parameters"][var][obj] = value
            elif data[0] == "DEFINE":
                udq_name = data[1]
                expression = "".join(data[2:-1])
                content["udq"][udq_name] = expression
            elif data[0] == "UNITS":
                udq_name = data[1]
                units = data[2]
                content["units"][udq_name] = units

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
        """Update current data with parsed UDQ definitions"""

        if self.config.keyword not in current_data:
            current_data[self.config.keyword] = {}

        for udq_name in parsed_data["udq"]:
            current_data[self.config.keyword][udq_name] = {
                "expression": parsed_data["udq"][udq_name],
                "parameters": parsed_data["parameters"],
                "units": parsed_data["units"].get(udq_name, None),
            }
