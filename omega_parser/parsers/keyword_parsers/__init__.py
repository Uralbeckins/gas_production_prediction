"""Keyword-specific parsers for TNavigator simulation files."""

from functools import lru_cache
from typing import *

from ..settings import get_parser_config
from .actnum import ACTNUMParser
from .arithmetic import ARITHMETICParser
from .arr import ARRParser
from .base import BaseKeywordParser
from .branprop import BRANPROPParser
from .compdat import COMPDATParser
from .complump import COMPLUMPParser
from .compoff import COMPOFFParser
from .coord import COORDParser
from .copy import COPYParser
from .dates import DATESParser
from .dimens import DIMENSParser
from .eqlnum import EQLNUMParser
from .equil import EQUILParser
from .fipnum import FIPNUMParser
from .gconprod import GCONPRODParser
from .gconsump import GCONSUMPParser
from .gecon import GECONParser
from .gefac import GEFACParser
from .gravity import GRAVITYParser
from .gruptree import GRUPTREEParser
from .include import INCLUDEParser
from .mapaxes import MAPAXESParser
from .maxvalue import MAXVALUEParser
from .minvalue import MINVALUEParser
from .netbalan import NETBALANParser
from .netcompa import NETCOMPAParser
from .nodeprop import NODEPROPParser
from .ntg import NTGParser
from .nwatrem import NWATREMParser
from .operater import OPERATERParser
from .opernum import OPERNUMParser
from .permx import PERMXParser
from .permy import PERMYParser
from .permz import PERMZParser
from .poro import POROParser
from .pvdg import PVDGParser
from .pvtnum import PVTNUMParser
from .pvtw import PVTWParser
from .restart import RESTARTParser
from .rocknum import ROCKNUMParser
from .rocktab import ROCKTABParser
from .satnum import SATNUMParser
from .sgfn import SGFNParser
from .start import STARTParser
from .swatinit import SWATINITParser
from .swfn import SWFNParser
from .swl import SWLParser
from .tstep import TSTEPParser
from .udq import UDQParser
from .vfpchk import VFPCHKParser
from .vfpprod import VFPPRODParser
from .wconhist import WCONHISTParser
from .wconprod import WCONPRODParser
from .wdfac import WDFACParser
from .wecon import WECONParser
from .wefac import WEFACParser
from .welopen import WELOPENParser
from .welspecs import WELSPECSParser
from .worklim import WORKLIMParser
from .workthp import WORKTHPParser
from .wpimult import WPIMULTParser
from .wtest import WTESTParser
from .wvfpdp import WVFPDPParser
from .wvfpexp import WVFPEXPParser
from .zcorn import ZCORNParser


@lru_cache
def get_keyword_parsers(*args, **kwargs) -> Dict[str, BaseKeywordParser]:
    parsers = {}
    for parser_name in get_parser_config("MainParser").parsers:
        parser = globals()[parser_name](*args, **kwargs)
        parsers[parser.config.keyword] = parser
    return parsers


kw_parsers = [
    "UDQParser",
    "PVDGParser",
    "WECONParser",
    "WEFACParser",
    "VFPPRODParser",
    "INCLUDEParser",
    "GRUPTREEParser",
    "DATESParser",
    "TSTEPParser",
    "RESTARTParser",
    "WELSPECSParser",
    "BRANPROPParser",
    "COMPDATParser",
    "WPIMULTParser",
    "WDFACParser",
    "WCONPRODParser",
    "COMPLUMPParser",
    "WVFPDPParser",
    "SATNUMParser",
    "DIMENSParser",
    "SGFNParser",
    "SWFNParser",
    "WCONHISTParser",
    "WELOPENParser",
    "PVTWParser",
    "GEFACParser",
    "GRAVITYParser",
    "SWATINITParser",
    "STARTParser",
    "GCONPRODParser",
    "NTGParser",
    "ZCORNParser",
    "ACTNUMParser",
    "MAPAXESParser",
    "COORDParser",
    "PERMXParser",
    "POROParser",
    "PERMYParser",
    "PERMZParser",
    "COPYParser",
    "MINVALUEParser",
    "MAXVALUEParser",
    "OPERATERParser",
    "OPERNUMParser",
    "SWLParser",
    "ROCKNUMParser",
    "ROCKTABParser",
    "EQLNUMParser",
    "EQUILParser",
    "ARRParser",
    "ARITHMETICParser",
    "FIPNUMParser",
    "NODEPROPParser",
    "COMPOFFParser",
    "VFPCHKParser",
    "WVFPEXPParser",
    "NETBALANParser",
    "GCONSUMPParser",
    "NWATREMParser",
    "WTESTParser",
    "GECONParser",
    "WORKTHPParser",
    "WORKLIMParser",
    "NETCOMPAParser",
    "PVTNUMParser",
]

__all__ = kw_parsers + [
    "get_keyword_parsers",
]
