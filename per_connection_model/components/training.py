"""Training component for fitting reservoir models"""

import warnings

warnings.filterwarnings("ignore")

import time
from typing import *

import numpy as np
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl, save_pkl

from ..logger import logger
from ..models.reservoir.model import ReservoirModel
from ..utils.common import filter_df, read_yaml, save_pkl, save_yaml
from .base import BaseComponent
from .feature_engineering import FeatureEngineeringComponent


class TrainingComponent(BaseComponent):
    """
    Component responsible for training the reservoir model.

    This component extracts training scenarios, reads performance data,
    loads selected features, initializes and fits a ReservoirModel,
    and saves the trained model for later use.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (TrainingComponentConfig):
            The component-specific configuration object.
    """

    def _execute(self) -> None:
        """
        Execute the training component's core logic.
        """

        # Read data
        dataset: Dataset = read_pkl(self.config.raw_data_dir)
        dataset.add_extra_data()

        if self.config.verbose:
            logger.info("Dataset has been read")

        pos, pos2 = 1, 2
        fe: FeatureEngineeringComponent = FeatureEngineeringComponent(
            config=self._config
        )
        fe._expand_features_buffer(dataset, pos=pos, pos2=pos2)
        fe._add_persistent_features(dataset)
        fe._add_non_persistent_features(dataset)
        fe._add_lag_features(dataset)

        if self.config.verbose:
            logger.info("Features have been added")

        scenarios = dataset.scenarios
        timestamps = dataset.perforation.metadata.primary.dt
        features_idx = dataset.perforation.features_idx
        X2 = dataset.perforation.features[pos2]
        C, T, N, F2 = X2.shape

        start_timestamp_idx = timestamps.index(self.config.start_timestamp)
        actual_start_timestamp_idx = timestamps.index(
            self.config.actual_start_timestamp
        )
        train_mask = self.config.get_subset_mask(scenarios, "train")

        FMASK = np.zeros((C, F2), dtype=np.bool_)
        PWMASK = np.zeros(C, dtype=np.bool_)
        for i, feats in read_yaml(
            path=self._get_save_path("FeatureSelectionSecondaryComponent")
            / "features.yaml"
        ).items():
            if feats == ["__piecewise__"]:
                PWMASK[i] = True
            else:
                idx = [features_idx[k][1] for k in feats]
                FMASK[i, idx] = True

        if self.config.verbose:
            logger.info("Data has been prepared")

        t0 = time.perf_counter()
        model = ReservoirModel(
            max_delta=self.config.prediction_adjustment_factor,
            bounds=self.config.bounds,
            fit_method=self.config.fit_method,
            epsilon=self.config.epsilon,
        )
        model.fit_scalers(
            dataset=dataset,
            pos2=pos2,
            target=self.config.target,
            features_to_scale=fe.config.get_features_to_scale(),
            time_mask=slice(start_timestamp_idx, None),
            scenarios_mask=train_mask,
        )
        model.fit(
            dataset=dataset,
            pos2=pos2,
            target=self.config.target,
            time_mask=slice(actual_start_timestamp_idx, None),
            scenarios_mask=train_mask,
            FMASK=FMASK,
            PWMASK=PWMASK,
            fe_component=fe,
        )
        logger.info(f"Training time = {time.perf_counter() - t0} seconds")

        if self.config.verbose:
            logger.info("Model has been trained")

        save_yaml(
            path=self._get_save_path() / f"feature_importance.yaml",
            data=model.get_features_importance(),
        )

        # Save the model
        save_pkl(path=self._get_save_path() / "model.pkl", data=model)
