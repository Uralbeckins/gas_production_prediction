"""Configuration management for omega_model."""

from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .logger import logger
from .utils.io import read_yaml


class DateRangeConfig(BaseModel):

    start: datetime
    end: datetime
    freq: str


class EvaluationComponentConfig(BaseModel):
    """Config for the EvaluationComponent"""

    # wells_to_plot: List[str] = Field(
    #     description=(
    #         "Array with well ids (e.g. ['1031', '1011'] for which to plot)"
    #     )
    # )

    evaluation_timestamps_outer: DateRangeConfig
    evaluation_timestamps: DateRangeConfig

    percentiles: List[Union[float, int]] = Field(
        description=(
            "Array with percentiles (e.g. [25, 50, 75, 95.5]) at which to calculate the ",
            "evaluation metrics",
        )
    )

    verbose: bool

    @model_validator(mode="after")
    def handler3(self) -> "EvaluationComponentConfig":
        """
        Validates provided configuration data

        Returns:
            EvaluationComponentConfig:
                Validated config.
        """

        for value in self.percentiles:
            if not (value >= 0 and value <= 100):
                msg = f"Percentile value must be in [0, 100], got {value}"
                logger.error(msg)
                raise ValueError(msg)

        return self


def get_component_config(
    config: Dict[str, Any],
    class_name: str,
) -> BaseModel:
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
    return globals()[config_class_name](**config)


###################################################################################
### MultiModelManager related config


# class DatasetPathConfig(BaseModel):

#     path_config_path: Path
#     schema_path: Path


class MetricsFilterConfig(BaseModel):

    metric: Optional[Literal["MAPE", "MAE"]] = None
    threshold: Optional[Union[int, float]] = None


class ReservoirModelConfig(BaseModel):

    model_type: Optional[Literal["LR", "DUMMY"]]
    ml_model_config: Dict[str, Any] = {}
    model_path: Optional[Path] = None


class MultiModelManagerConfig(BaseModel):
    """
    Config class for a MultiModelManager
    """

    start_timestamp: datetime

    # dataset_path_config: DatasetPathConfig
    dataset_path: Path
    cbp_init_path: Path
    cbp_metrics_filter: MetricsFilterConfig = MetricsFilterConfig()
    bswat_metrics_filter: MetricsFilterConfig = MetricsFilterConfig()
    eval_config: EvaluationComponentConfig

    enable_inflow_model: bool = True
    enable_reservoir_model: bool = True

    reservoir_model_config: Dict[Literal["CBP", "BSWAT"], ReservoirModelConfig]

    @model_validator(mode="after")
    def validate(self) -> "MultiModelManagerConfig":

        if not (self.enable_inflow_model or self.enable_reservoir_model):
            msg = "All models are disabled!!!"
            logger.error(msg)
            raise ValueError()

        return self


class PipelineConfig(BaseModel):

    save_dir: Path

    @model_validator(mode="after")
    def validate(self) -> "PipelineConfig":

        for v in ("save_dir",):

            if not getattr(self, v).exists():
                msg = f"{v} does not exist: {getattr(self, v)}"
                logger.error(msg)
                raise FileNotFoundError(msg)

            if not getattr(self, v).is_dir():
                msg = f"{v} must be a path to a directory: {getattr(self, v)}"
                logger.error(msg)
                raise ValueError(msg)

        return self
