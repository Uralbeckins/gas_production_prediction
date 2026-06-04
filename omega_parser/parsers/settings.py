"""Configuration management for omega_parser."""

import re
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field, model_validator

from ..data import ParsedContent
from ..logger import logger
from ..utils.common import read_json, read_yaml

# Reading config data and params data
config_path = files("omega_parser") / "config" / "config.yaml"
data_path = files("omega_parser") / "package_data" / "keyword_section.json"
config: Dict[str, Any] = read_yaml(config_path)
kw_sections: Dict[str, List[str]] = read_json(data_path)


class BaseParserConfig(BaseModel):
    """
    Defines the `BaseParserConfig` class, which represents
    common configuration parameters for all parsers.
    """

    timestamp_format: str = "%d %b %Y %H:%M:%S"


class MajorParserConfig(BaseParserConfig):

    extensions: List[str] = Field(
        description="List of valid file extensions",
    )

    @model_validator(mode="after")
    def handler(self) -> "BaseParserConfig":
        """
        Validates path parameters

        Returns:
            BaseParserConfig:
                The validated configuration.
        """

        def _is_valid_file_extension(extension: str) -> bool:
            """
            Check if a given string is possibly a valid file extension.

            Args:
                extension (str):
                    The string to check

            Returns:
                bool:
                    True if the string could be a valid file extension, False otherwise
            """
            if not isinstance(extension, str):
                return False

            # Check if string is empty
            if not extension:
                return False

            # Must start with a dot
            if not extension.startswith("."):
                return False

            # Must have at least one character after the dot
            if len(extension) < 2:
                return False

            # Extract the part after the dot
            ext_part = extension[1:]

            # Check length (most extensions are 1-10 characters, but allow up to 20 for flexibility)
            if len(ext_part) > 20:
                return False

            # Check if it contains only valid characters
            # Valid characters: letters, numbers, and some special characters like hyphens
            if not re.match(r"^[a-zA-Z0-9\-_]+$", ext_part):
                return False

            # Additional check: shouldn't start or end with hyphen or underscore
            if ext_part.startswith(("-", "_")) or ext_part.endswith(("-", "_")):
                return False

            return True

        for extension in self.extensions:
            if not _is_valid_file_extension(extension):
                msg = f"Passed an invalid extension: {extension}"
                logger.error(msg)
                raise ValueError(msg)

        return self


class MainParserConfig(MajorParserConfig):
    """
    Configuration parameters for MainParser class
    """

    end_keyword: str = Field(description=None)
    parsers: List[str] = Field(description=None)

    keywords_with_special_treatment: List[str] = Field(description=None)


class KeywordParserConfig(BaseParserConfig):
    """
    Common configuration parameters for parsing keyword data
    """

    keyword: str = Field(description="Corresponding keyword")

    # clean: bool = Field(
    #     description="Whether to do extensive cleaning before passing data to the parser",
    #     default=True,
    # )

    split: bool = Field(
        description="Whether to split data before passing data to the parser (also removes empty lines)",
        default=True,
    )

    valid_sections: List[str] = []

    @model_validator(mode="after")
    def get_sections(self) -> "BaseParserConfig":
        """
        Retrieves sections data for a given keyword

        Returns:
            BaseParserConfig:
                The updated configuration.
        """

        if self.keyword not in kw_sections:
            msg = f"No sections data specified for keyword {self.keyword}"
            logger.error(msg)
            raise ValueError(msg)

        sections = kw_sections[self.keyword]
        if (
            isinstance(sections, list)
            and all(isinstance(v, str) for v in sections)
            and all(v in ParsedContent().model_dump() for v in sections)
        ):
            self.valid_sections = sections
        else:
            msg = f"Invalid sections data specified for keyword {self.keyword}"
            logger.error(msg)
            raise TypeError(msg)

        return self


class DATESParserConfig(KeywordParserConfig):
    """
    Common configuration parameters for subparsers
    """


class RESTARTParserConfig(KeywordParserConfig):
    """
    Common configuration parameters for subparsers
    """


class TSTEPParserConfig(KeywordParserConfig):
    """
    Common configuration parameters for subparsers
    """


class VFPPRODParserConfig(KeywordParserConfig):
    """
    Configuration parameters for VFPPRODParser class
    """


class PVDGParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PVDGParser class
    """


class WECONParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WECONParser class
    """


class WEFACParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WEFACParser class
    """


class WELSPECSParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WELSPECSParser class
    """


class UDQParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WECONParser class
    """


class GRUPTREEParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GRUPTREE class
    """


class INCLUDEParserConfig(KeywordParserConfig):
    """
    Configuration parameters for INCLUDEParser class
    """


class BRANPROPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for BRANPROPParser class
    """


class COMPDATParserConfig(KeywordParserConfig):
    """
    Configuration parameters for COMPDATParser class
    """


class WPIMULTParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WPIMULTParser class
    """


class WDFACParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WDFACParser class
    """


class WCONPRODParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WCONPRODParser class
    """


class COMPLUMPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for COMPLUMPParser class
    """


class WVFPDPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WVFPDPParser class
    """


class SATNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for SATNUMParser class
    """


class DIMENSParserConfig(KeywordParserConfig):
    """
    Configuration parameters for DIMENSParser class
    """


class SWFNParserConfig(KeywordParserConfig):
    """
    Configuration parameters for SWFNParser class
    """


class SGFNParserConfig(KeywordParserConfig):
    """
    Configuration parameters for SGFNParser class
    """


class WCONHISTParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WCONHISTParser class
    """


class WELOPENParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WELOPENParser class
    """


class PVTWParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PVTWParser class
    """


class GEFACParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GEFACParser class
    """


class GRAVITYParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GRAVITYParser class
    """


class SWATINITParserConfig(KeywordParserConfig):
    """
    Configuration parameters for SWATINITParser class
    """


class STARTParserConfig(KeywordParserConfig):
    """
    Configuration parameters for STARTParser class
    """


class GCONPRODParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GCONPRODParser class
    """


class NTGParserConfig(KeywordParserConfig):
    """
    Configuration parameters for NTGParser class
    """


class ZCORNParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ZCORNParser class
    """


class ACTNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ACTNUMParser class
    """


class MAPAXESParserConfig(KeywordParserConfig):
    """
    Configuration parameters for MAPAXESParser class
    """


class COORDParserConfig(KeywordParserConfig):
    """
    Configuration parameters for COORDParser class
    """


class PERMXParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PERMXParser class
    """


class PERMYParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PERMYParser class
    """


class PERMZParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PERMZParser class
    """


class POROParserConfig(KeywordParserConfig):
    """
    Configuration parameters for POROParser class
    """


class COPYParserConfig(KeywordParserConfig):
    """
    Configuration parameters for COPYParser class
    """


class MINVALUEParserConfig(KeywordParserConfig):
    """
    Configuration parameters for MINVALUEParser class
    """


class MAXVALUEParserConfig(KeywordParserConfig):
    """
    Configuration parameters for MAXVALUEParser class
    """


class OPERATERParserConfig(KeywordParserConfig):
    """
    Configuration parameters for OPERATERParser class
    """


class OPERNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for OPERNUMParser class
    """


class SWLParserConfig(KeywordParserConfig):
    """
    Configuration parameters for SWLParser class
    """


class ROCKNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ROCKNUMParser class
    """


class ROCKTABParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ROCKTABParser class
    """


class EQLNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for EQLNUMParser class
    """


class EQUILParserConfig(KeywordParserConfig):
    """
    Configuration parameters for EQUILParser class
    """


class ARRParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ARRParser class
    """


class ARITHMETICParserConfig(KeywordParserConfig):
    """
    Configuration parameters for ARITHMETICParser class
    """


class FIPNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for FIPNUMParser class
    """


class NODEPROPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for NODEPROPParser class
    """


class COMPOFFParserConfig(KeywordParserConfig):
    """
    Configuration parameters for COMPOFFParser class
    """


class VFPCHKParserConfig(KeywordParserConfig):
    """
    Configuration parameters for VFPCHKParser class
    """


class WVFPEXPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WVFPEXPParser class
    """


class NETBALANParserConfig(KeywordParserConfig):
    """
    Configuration parameters for NETBALANParser class
    """


class GCONSUMPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GCONSUMPParser class
    """


class NWATREMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for NWATREMParser class
    """


class WTESTParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WTESTParser class
    """


class GECONParserConfig(KeywordParserConfig):
    """
    Configuration parameters for GECONParser class
    """


class WORKTHPParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WORKTHPParser class
    """


class WORKLIMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for WORKLIMParser class
    """


class NETCOMPAParserConfig(KeywordParserConfig):
    """
    Configuration parameters for NETCOMPAParser class
    """


class PVTNUMParserConfig(KeywordParserConfig):
    """
    Configuration parameters for PVTNUMParser class
    """


class RSMParserConfig(MajorParserConfig):
    """
    Configuration parameters for RSMParser class
    """

    end_of_file_offset: int = Field(
        description="Number of lines to not consider at the end of a file",
        ge=0,
    )


class RSMParserParallelConfig(MajorParserConfig):
    """
    Configuration parameters for RSMParserParallel class
    """


class UNSMRYParserConfig(MajorParserConfig):
    """
    Configuration parameters for UNSMRYParser class
    """


###################################################################
### RESULTS BINARY FILES PARSERS


class BaseResParserConfig(BaseParserConfig):
    """
    Configuration parameters for BaseResParser class
    """

    resfile_name: str


class OutsolTsMapsParserConfig(BaseResParserConfig):
    """
    Configuration parameters for outsol_ts_map.res binary parser.
    """


@lru_cache
def get_parser_config(class_name: str) -> BaseParserConfig:
    """
    Returns parser configuration given its class name.

    Args:
        class_name (str):
            Class name of the parser

    Returns:
        BaseParserConfig:
            Instance of the config

    """
    config_class_name = f"{class_name}Config"
    return globals()[config_class_name](
        **config[config_class_name],
    )
