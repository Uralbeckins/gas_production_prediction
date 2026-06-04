"""
Omega Parser - A modern Python library for parsing TNavigator files
and managing actual data context.
"""

__version__ = "0.9.1"
__author__ = "Egor Udalov"
__email__ = "egor_udalov@mail.ru"

from .cleaner import Cleaner
from .context import ContextManager
from .data_extractors import RSMDataExtractor, UNSMRYDataExtractor
from .parsers import (
    MainParser,
    OutsolTsMapsParser,
    RSMParser,
    RSMParserParallel,
    UNSMRYParser,
)
from .query import QueryProcessor

__all__ = [
    "Cleaner",
    "MainParser",
    "RSMParser",
    "UNSMRYParser",
    "ContextManager",
    "QueryProcessor",
    "RSMDataExtractor",
    "OutsolTsMapsParser",
    "RSMParserParallel",
    "UNSMRYDataExtractor",
]
