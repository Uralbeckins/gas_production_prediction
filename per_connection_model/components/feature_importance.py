"""Prediction component for generating model predictions"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import *

from omega_parser.utils.common import read_pkl

from ..logger import logger
from ..models.reservoir.model import ReservoirModel
from .base import BaseComponent
from ..utils.common import save_yaml
from ..utils.metrics import calculate_metrics
from ..utils.dataset import prepare_dataset


class FeatureImportanceComponent(BaseComponent):
    """
    Component for estimating the importance of the features for
    a trained model.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def _execute(self) -> None:
        """
        Execute the prediction component's core logic.
        """

        rng = np.random.default_rng(self.config.seed)

        model: ReservoirModel = read_pkl(
            path=Path(self._get_save_path("TrainingComponent"), "model.pkl")
        )

        if self.config.verbose:
            logger.info("Model has been read")

        pos, pos2 = 1, 2
        (
            dataset,
            _,
            _,
            _,
            actual_start_timestamp_idx,
            eval_time_mask,
            _,
            _,
        ) = prepare_dataset(self.config.raw_data_dir, pos, pos2, self._config)

        features_names2 = dataset.perforation.features_names[pos2]
        features_idx = dataset.perforation.features_idx
        target_idx = features_idx[self.config.target]
        Y = dataset.perforation.features[target_idx[0]][..., target_idx[1]][
            :, eval_time_mask
        ].copy()
        eval_time_mask = np.array(
            [
                k
                in pd.date_range(
                    **self.config.evaluation_timestamps.model_dump()
                )
                for k in dataset.perforation.metadata.primary.dt[
                    actual_start_timestamp_idx:
                ]
            ],
            dtype=np.bool_,
        )

        if self.config.verbose:
            logger.info("Data has been prepared")

        # Baseline metric
        metric_name = f"{self.config.metric}p{self.config.percentile}"
        baseline_metric_value = calculate_metrics(
            Y=Y,
            Y_pred=model.predict(
                dataset=dataset,
                start_timestamp_idx=actual_start_timestamp_idx,
                pos=pos,
                pos2=pos2,
                autoregression=False,
            )[:, eval_time_mask],
            CMASK=dataset.perforation.metadata.group_to_scenarios_mask,
            epsilon=1e-8,
            percentile=self.config.percentile,
            axis=(0, 1, 2),
        )[metric_name]

        if self.config.verbose:
            logger.info(f"Baseline {metric_name} = {baseline_metric_value}")

        # Calculate FI for each feature

        importance = np.zeros(len(features_names2), dtype=np.float32)

        for feat in features_names2:

            idx1, idx2 = features_idx[feat]

            F_orig = dataset.perforation.features[idx1][..., idx2].copy()

            metrics = []
            for i in range(self.config.n_permurations):

                perm_idx = rng.random(F_orig.shape).argsort(axis=1)
                dataset.perforation.features[idx1][..., idx2] = (
                    np.take_along_axis(F_orig, perm_idx, axis=1)
                )

                Y_pred = model.predict(
                    dataset=dataset,
                    start_timestamp_idx=actual_start_timestamp_idx,
                    pos=pos,
                    pos2=pos2,
                    apply_fe_component_before=False,
                    autoregression=False,
                )[:, eval_time_mask]
                metric = calculate_metrics(
                    Y=Y,
                    Y_pred=Y_pred,
                    CMASK=dataset.perforation.metadata.group_to_scenarios_mask,
                    epsilon=1e-8,
                    percentile=self.config.percentile,
                    axis=(0, 1, 2),
                )[metric_name]

                logger.info(f"{feat}|{i} - {metric_name} = {metric}")
                metrics.append(metric)

            dataset.perforation.features[idx1][..., idx2] = F_orig.copy()

            importance[idx2] = baseline_metric_value - np.median(metrics)
            if self.config.metric_ascending:
                importance[idx2] = -importance[idx2]

            if self.config.verbose:
                logger.info(f"{feat} - importance = {importance[idx2]}")

        importance = dict(
            zip(
                features_names2, list(map(float, importance / sum(importance)))
            )
        )

        if self.config.verbose:
            logger.info(
                "Feature importance has been calculated for all features"
            )

        save_yaml(
            data=importance,
            path=self._get_save_path() / "feature_importance.yaml",
        )
