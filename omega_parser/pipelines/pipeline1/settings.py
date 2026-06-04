"""Configuration management"""

from datetime import datetime
from pathlib import Path
from typing import *

from pydantic import BaseModel, Field, model_validator

from ...data.simple import DatafileGroups, DataLevel, DType
from ...logger import logger

###################################################################################
### Extra config


class ProcessorConfig(BaseModel):

    method: str
    kwargs: Dict[str, Any] = Field(default={})


class ProcessingPipelineConfig(BaseModel):
    """Config for the PreprocessingComponent"""

    processors: List[ProcessorConfig] = Field(
        description=("List of processors that somehow modify the data.")
    )

    skip: bool = Field(description="Whether to skip the processing pipeline")


###################################################################################
### Components related config


class BaseComponentConfig(BaseModel):
    """Base config for processing components"""

    scenarios: List[str] = Field(
        description="List of scenarios to train a reservoir model on",
        default=[],
    )

    base_dir: Path = Field(
        description=(
            "Path to a directory where all related files will be saved and stored"
        ),
    )

    save_dir: Path = Field(
        description=(
            "Path where data for the corresponding component should be saved "
            "relative to base_dir"
        ),
    )

    skip: bool = Field(
        description="Whether to skip the execution of a corresponding component",
        default=False,
    )

    verbose: int = Field(
        ge=0,
        default=0,
        description="Verbosity level",
    )

    start_timestamp: Optional[datetime] = Field(
        default=None, desc="Timestamp before which the data must be omitted"
    )

    @model_validator(mode="after")
    def handler(self) -> "BaseComponentConfig":
        """
        Validates or transforms parameters

        Returns:
            BaseComponentConfig:
                The validated and transformed configuration.
        """

        if self.base_dir is not None:
            if not self.base_dir.exists():
                msg = f"base_dir path does not exist: {self.base_dir}"
                logger.error(msg)
                raise OSError(msg)
            if not self.base_dir.is_dir():
                msg = f"base_dir must be a path to a directory: {self.base_dir}"
                logger.error(msg)
                raise OSError(msg)
        else:
            logger.warning("Base dir was not specified")

        if self.save_dir is not None:
            path = self.base_dir / self.save_dir
            path.mkdir(exist_ok=True, parents=False)
        else:
            logger.warning("Save dir was not specified")

        if "HISTORY" in self.scenarios:
            msg = f"'HISTORY' can not be specified as a scenario name in 'scenarios'"
            logger.error(msg)
            raise RuntimeError(msg)

        return self


class DatafileCleaningComponentConfig(BaseComponentConfig):
    """Config for the DatafileCleaningComponent"""

    data_dir: Path = Field(
        description="Path to a directory with .DATA files and all connected files"
    )


class DatafileParsingComponentConfig(BaseComponentConfig):
    """Config for the DatafileParsingComponent"""

    history_rel_dir: Path = Field(description="Relative path to history .DATA file")
    scenarios_rel_dir: Dict[str, Path] = Field(
        description="Maps a scenario to a relative path to its .DATA file"
    )
    mnemonics: Dict[DatafileGroups, List[str]] = Field(
        description="Maps a data level to a list of mnemonics which must be parsed"
    )
    name_max_length: Optional[int] = Field(
        description=(
            "Maximum length of names. Can be applied for group_id or similar columns."
            "If None, then there are no restrictions."
        )
    )

    @model_validator(mode="after")
    def handler2(self) -> "DatafileParsingComponentConfig":
        """
        Validates or transforms parameters

        Returns:
            DatafileParsingComponentConfig:
                The validated and transformed configuration.
        """

        scens = [k for k in self.scenarios if k not in self.scenarios_rel_dir]
        if scens:
            n = len(scens)
            msg = f"Found {n} scenarios in `scenarios` that are not present in `scenarios_rel_dir`: {scens}"
            logger.error(msg)
            raise ValueError(msg)

        return self


class ResultsParsingComponentConfig(BaseComponentConfig):
    """Config for the ResultsParsingComponent"""

    data_dir: Path = Field(description="Path to a directory with results data")
    history_rel_dir: Path = Field(description="Relative path to history results")
    scenarios_rel_dir: Dict[str, Path] = Field(
        description="Maps a scenario to a relative path to its results directory"
    )
    mnemonics: Dict[DataLevel, Dict[str, DType]] = Field(
        description="Maps a data level to a dict of mnemonics (with dtypes) which must be parsed"
    )
    mnemonics_groups: Optional[List[List[DataLevel]]] = Field(
        description=(
            "Mnemonic groups which must be parsed at the same time. If a mnemonic from `mnemonics` is "
            "not mentioned here, then it is parsed separately by default"
        )
    )
    io_mode: Literal["preload", "mmap", "stream"] = Field(
        default="stream",
        description="How to access the .UNSMRY file. Defaults to `stream`",
    )

    blocks_coordinates_file_path: Optional[Path] = Field(
        description="Path of a txt file with blocks coordinates. Used whenever a block level data is parsed."
    )

    @model_validator(mode="after")
    def handler2(self) -> "ResultsParsingComponentConfig":
        """
        Validates or transforms parameters

        Returns:
            ResultsParsingComponentConfig:
                The validated and transformed configuration.
        """

        if self.mnemonics_groups is not None:
            odd_mn = [
                k for v in self.mnemonics_groups for k in v if k not in self.mnemonics
            ]
            if odd_mn:
                n = len(odd_mn)
                msg = f"Found {n} mnemonics in `mnemonics_groups` that are not present in `mnemonics`: {odd_mn}"
                logger.error(msg)
                raise ValueError(msg)

        scens = [k for k in self.scenarios if k not in self.scenarios_rel_dir]
        if scens:
            n = len(scens)
            msg = f"Found {n} scenarios in `scenarios` that are not present in `scenarios_rel_dir`: {scens}"
            logger.error(msg)
            raise ValueError(msg)

        if self.blocks_coordinates_file_path is not None:
            if not (
                self.blocks_coordinates_file_path.is_file()
                and self.blocks_coordinates_file_path.suffix == ".txt"
            ):
                msg = "`blocks_coordinates_file_path` must point to an existing .txt file (if specified)"
                logger.error(msg)
                raise RuntimeError(msg)

        if (self.blocks_coordinates_file_path is None) and (
            DataLevel.block in self.mnemonics
        ):
            msg = "`blocks_coordinates_file_path` must be specified when `block` level data is to be parsed"
            logger.error(msg)
            raise ValueError(msg)

        return self


class PreprocessingComponentConfig(BaseComponentConfig):
    """Config for the PreprocessingComponent"""

    pipelines: Optional[Dict[str, ProcessingPipelineConfig]] = Field(
        description=("Maps a processing pipeline to a its configuration")
    )

    @model_validator(mode="after")
    def handler2(self) -> "PreprocessingComponentConfig":
        """
        Validates or transforms parameters

        Returns:
            PreprocessingComponentConfig:
                The validated and transformed configuration.
        """

        return self


def get_component_config(
    config: Dict[str, Any],
    class_name: str,
) -> BaseComponentConfig:
    """
    Returns component configuration given the config file content and a class name.

    Args:
        config (Dict[str, Any]):
            Dictionary with the overall config.
        class_name (str):
            Class name of the component

    Returns:
        BaseComponentConfig:
            Instance of the config
    """
    config_class_name = f"{class_name}Config"
    return globals()[config_class_name](
        **config["default"],
        **config["components"][class_name],
    )
