"""Prediction component for generating model predictions"""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path
from typing import *
import time

from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl, save_pkl

from ..logger import logger
from ..models.reservoir.model import ReservoirModel
from .base import BaseComponent


class PredictionComponent(BaseComponent):
    """
    Component for generating predictions using a trained model.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def _execute(self) -> None:
        """
        Execute the prediction component's core logic.

        Loads the trained model and generates predictions for all
        configured scenarios. Predictions are saved to CSV files
        in the component's output directory.
        """

        model: ReservoirModel = read_pkl(
            path=Path(self._get_save_path("TrainingComponent"), "model.pkl")
        )

        if self.config.verbose:
            logger.info("Model has been read")

        # Read data
        dataset: Dataset = read_pkl(self.config.raw_data_dir)
        dataset.add_extra_data()

        if self.config.verbose:
            logger.info("Dataset has been read")

        pos, pos2 = 1, 2
        target_idx = dataset.perforation.features_idx[self.config.target]
        actual_start_timestamp_idx = (
            dataset.perforation.metadata.primary.dt.index(
                self.config.actual_start_timestamp
            )
        )

        if self.config.verbose:
            logger.info("Data has been prepared")

        t0 = time.perf_counter()
        model.predict(
            dataset=dataset,
            start_timestamp_idx=actual_start_timestamp_idx,
            pos=pos,
            pos2=pos2,
        )
        logger.info(f"Prediction time = {time.perf_counter() - t0} seconds")

        if self.config.verbose:
            logger.info("Predictions have been made")

        Y_pred = dataset.perforation.features[target_idx[0]][
            ..., target_idx[1]
        ]
        save_pkl(data=Y_pred, path=self._get_save_path() / "pred.pkl")
