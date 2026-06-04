"""Data structure analysis and determination for parsed content."""

from typing import *

from pydantic import BaseModel

from ..logger import logger


class BaseContent(BaseModel):
    """Base class for parsed content structures."""


class ParsedContent(BaseContent):
    """Main content structure for parsed simulation files.

    Contains all sections of a parsed simulation file with their respective
    keywords and data.

    Attributes:
        undefined (Dict[str, Any]):
            Keywords that couldn't be assigned to specific sections.
        RUNSPEC (Dict[str, Any]):
            Run specification keywords and data.
        GRID (Dict[str, Any]):
            Grid definition keywords and data.
        EDIT (Dict[str, Any]):
            Grid modification keywords and data.
        PROPS (Dict[str, Any]):
            Fluid and rock properties keywords and data.
        REGIONS (Dict[str, Any]):
            Region definition keywords and data.
        SOLUTION (Dict[str, Any]):
            Initial conditions keywords and data.
        SUMMARY (Dict[str, Any]):
            Summary output keywords and data.
        SCHEDULE (Dict[str, Any]):
            Schedule section with default and timestamped keywords.
        SCHEDULE_tmp (Dict[str, Any]):
            Data that is yet to be assigned to a certain timestamp in
            Schedule section.
        keywords_order (List[Tuple[str, str, int]]):
            List that holds keywords with the corresponding sections in
            the order of occurrence
    """

    undefined: Dict[str, Any] = {}
    RUNSPEC: Dict[str, Any] = {}
    GRID: Dict[str, Any] = {}
    EDIT: Dict[str, Any] = {}
    PROPS: Dict[str, Any] = {}
    REGIONS: Dict[str, Any] = {}
    SOLUTION: Dict[str, Any] = {}
    SUMMARY: Dict[str, Any] = {}
    SCHEDULE: Dict[str, Any] = {}
    SCHEDULE_tmp: Dict[str, Any] = {}

    keywords_order: List[Tuple[str, str, int]] = []
