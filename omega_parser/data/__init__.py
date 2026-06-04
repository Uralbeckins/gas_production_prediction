"""Data structures for omega_parser."""

from .context import ContextContent
from .datafile import ParsedContent
from .event import EventsRegistry
from .timestamp import Timestamp
from .vfp import VFPTable, VFPTables

__all__ = [
    "ContextContent",
    "ParsedContent",
    "Timestamp",
    "VFPTable",
    "VFPTables",
    "EventsRegistry",
]
