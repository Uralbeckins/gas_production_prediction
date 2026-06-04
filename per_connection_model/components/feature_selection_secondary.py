"""Feature selection component using brute force search"""

import warnings

warnings.filterwarnings("ignore")

from typing import *

import numpy as np
import pandas as pd
from tqdm.std import tqdm
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl, save_pkl

from ..logger import logger
from ..utils.common import filter_df, read_yaml, save_yaml
from ..utils.metrics import calculate_metrics
from .base import BaseComponent
from .feature_engineering import FeatureEngineeringComponent


class FeatureSelectionSecondaryComponent(BaseComponent):

    def _execute(self) -> None:

        if not self.config.apply:
            save_yaml(
                path=self._get_save_path() / "features.yaml",
                data=read_yaml(
                    self._get_save_path("FeatureSelectionComponent")
                    / "features.yaml"
                ),
            )

            logger.info(
                "FS secondary component is not applied since apply = False. Keeping selected features intact"
            )
            return

        # Read data
        dataset: Dataset = read_pkl(self.config.raw_data_dir)
        dataset.add_extra_data()

        if self.config.verbose:
            logger.info("Dataset has been read")

        pos, pos2 = 1, 2
        fe_component = FeatureEngineeringComponent(config=self._config)
        fe_component._expand_features_buffer(dataset, pos=pos, pos2=pos2)
        fe_component._add_persistent_features(dataset)
        fe_component._add_non_persistent_features(dataset)
        fe_component._add_lag_features(dataset)

        if self.config.verbose:
            logger.info("Features have been added")

        scenarios = dataset.scenarios
        timestamps = dataset.perforation.metadata.primary.dt
        target_idx = dataset.perforation.features_idx[self.config.target]
        Y = dataset.perforation.features[target_idx[0]][..., target_idx[1]]
        CMASK = dataset.perforation.metadata.group_to_scenarios_mask
        C, T, N, F = dataset.perforation.features[pos2].shape

        train_mask = self.config.get_subset_mask(scenarios, "train")
        val_mask = self.config.get_subset_mask(scenarios, "train + val")

        eval_timestamps = pd.date_range(
            **self.config.evaluation_timestamps.model_dump()
        )
        time_mask = np.array(
            [k in eval_timestamps for k in timestamps],
            dtype=np.bool_,
        )

        if self.config.verbose:
            logger.info("Data has been prepared")

        fs_dir = self._get_save_path("FeatureSelectionComponent")
        features = read_yaml(fs_dir / "features.yaml")

        metric_name = f"{self.config.metric}p{self.config.percentile}"
        metrics_df = (
            pd.read_parquet(list(fs_dir.glob("*.parquet"))[0])[
                ["conn_id", metric_name]
            ]
            .sort_values(
                by=["conn_id", metric_name],
                ascending=[True, self.config.metric_ascending],
            )
            .groupby("conn_id")
            .first()
            .reset_index()
        )

        if self.config.verbose:
            logger.info("FeatureSelection metrics have been read")

        mask = (
            metrics_df[metric_name] > self.config.metric_threshold
            if self.config.metric_ascending
            else metrics_df[metric_name] < self.config.metric_threshold
        )

        metrics_df = metrics_df.loc[mask].reset_index()
        perfs_to_fit = metrics_df["conn_id"].values

        perfs_mask = np.zeros(C, dtype=np.bool_)
        perfs_mask[perfs_to_fit] = True

        if perfs_mask.sum() > 0:

            if self.config.verbose:
                n = perfs_mask.sum()
                perc = round(n / len(perfs_mask) * 100, 1)
                logger.info(
                    f"Found {perfs_mask.sum()} ({perc} %) connections with bad enough {metric_name}. "
                    f"Estimating the performance of a piecewise model for them"
                )

            Y_true = Y[perfs_mask][:, time_mask][..., val_mask]
            Y_pred = np.broadcast_to(
                Y[perfs_mask][:, time_mask][..., train_mask].mean(2)[
                    ..., None
                ],
                Y_true.shape,
            )

            pw_metrics = calculate_metrics(
                Y=Y_true,
                Y_pred=Y_pred,
                CMASK=CMASK[perfs_mask, val_mask],
                percentile=self.config.percentile,
            )
            pd.DataFrame(
                pw_metrics, index=pd.Index(perfs_to_fit, name="conn_id")
            ).to_csv(self._get_save_path() / "metrics.csv")

            pw_metrics = pw_metrics[metric_name]
            orig_metric = metrics_df[metric_name].values

            mask = (
                pw_metrics < orig_metric - self.config.metric_eps
                if self.config.metric_ascending
                else pw_metrics > orig_metric + self.config.metric_eps
            )

            n = sum(mask)
            if self.config.verbose:
                n_cases = min(sum(mask), 10)
                logger.info(
                    f"Piecewise model improved {metric_name} for {n} connections given "
                    f"the metric epsilon {self.config.metric_eps}. "
                    f"Top {n_cases} case(s): {perfs_to_fit[mask][:n_cases]}"
                )

            for perf in perfs_to_fit[mask]:
                features[perf] = ["__piecewise__"]

        save_yaml(path=self._get_save_path() / "features.yaml", data=features)
