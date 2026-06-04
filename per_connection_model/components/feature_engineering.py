"""Feature engineering component for adding new features to data"""

from pathlib import Path
from typing import *

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from tqdm.std import tqdm
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl, save_pkl

from ..logger import logger
from ..models.inflow import *
from ..utils.common import filter_df
from .base import BaseComponent


class FeatureEngineeringComponent(BaseComponent):
    """
    Component for engineering features from prepared data.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        # Interpolator
        # self.interpolator: Interpolator = None
        # if self.config.interpolator_tables_path is not None:
        #     self.interpolator = Interpolator(
        #         tables={
        #             v.stem: pd.read_csv(v)
        #             for v in self.config.interpolator_tables_path.glob("*")
        #         }
        #     )

    # @staticmethod
    # def _add_updown_perf_features(
    #     df: pd.DataFrame, new_col_name: str
    # ) -> pd.DataFrame:
    #     """
    #     Add features for each perforation for each timestamp from adjacent ones

    #     Args:
    #         df (pd.DataFrame):
    #             Input DataFrame containing well_id, dt, perf_K columns.
    #         new_col_name (str):
    #             Name for the feature column to add.

    #     Returns:
    #         pd.DataFrame:
    #             DataFrame with the new perf feature columns added.
    #     """
    #     df_near = df.sort_values(["well_id", "dt", "perf_K"]).groupby(
    #         ["well_id", "dt"]
    #     )[[f"{new_col_name}"]]

    #     df_near_plus = df_near.shift(periods=1, fill_value=0).rename(
    #         {f"{new_col_name}": f"{new_col_name}+"}, axis=1
    #     )

    #     df_near_minus = df_near.shift(periods=-1, fill_value=0).rename(
    #         {f"{new_col_name}": f"{new_col_name}-"}, axis=1
    #     )

    #     return pd.concat([df, df_near_minus, df_near_plus], axis=1)

    # def _add_cbp_median(
    #     self, df: pd.DataFrame, new_col_name: str
    # ) -> pd.DataFrame:

    #     assert new_col_name == "CBP_p50"
    #     scenario = df["test_id"].iloc[0]
    #     for v in ["ALL_WELLS", "OLD_WELLS"]:
    #         if scenario in self.cbp_median_tables[v]["test_id"].unique():
    #             merged = df.merge(
    #                 self.cbp_median_tables[v]
    #                 .query("test_id==@scenario")
    #                 .drop("test_id", axis=1),
    #                 how="left",
    #                 on=["well_id", "dt"],
    #             )
    #             break

    #     return merged.bfill()

    # def _add_1_bg(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "1_BG"
    #     df["1_BG"] = self.interpolator.compute(
    #         function="1_BG",
    #         values=df["CBP"],
    #         regions=df["PVTNUM"],
    #     )
    #     return df

    # def _add_1_μg(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "1_μG"

    #     df["1_μG"] = self.interpolator.compute(
    #         function="1_(BG*μG)",
    #         values=df["CBP"],
    #         regions=df["PVTNUM"],
    #     ) / self.interpolator.compute(
    #         function="1_BG",
    #         values=df["CBP"],
    #         regions=df["PVTNUM"],
    #     )

    #     return df

    # def _add_spb(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "SPB"
    #     df["SPB"] = (
    #         df["BSWAT"]
    #         * self.interpolator.compute(
    #             function="1_BG",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #         * df["PORO"]
    #         * self.interpolator.compute(
    #             function="mPORO",
    #             values=df["CBP"] - df["CBP_init"],
    #             regions=df["ROCKNUM"],
    #         )
    #     )
    #     return df

    # def _add_spbnv(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "SPBNV"
    #     spb = (
    #         df["BSWAT"]
    #         * self.interpolator.compute(
    #             function="1_BG",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #         * df["PORO"]
    #         * self.interpolator.compute(
    #             function="mPORO",
    #             values=df["CBP"] - df["CBP_init"],
    #             regions=df["ROCKNUM"],
    #         )
    #     )
    #     df["SPBNV"] = spb.astype(float) * df["NTG"] * df["VOLUME"]
    #     return df

    # def _add_lspb(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "LSPB"
    #     spb = (
    #         df["BSWAT"]
    #         * self.interpolator.compute(
    #             function="1_BG",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #         * df["PORO"]
    #         * self.interpolator.compute(
    #             function="mPORO",
    #             values=df["CBP"] - df["CBP_init"],
    #             regions=df["ROCKNUM"],
    #         )
    #     )
    #     df["LSPB"] = np.log1p(spb.astype(float))
    #     return df

    # def _add_lspbnv(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "LSPBNV"
    #     spb = (
    #         df["BSWAT"]
    #         * self.interpolator.compute(
    #             function="1_BG",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #         * df["PORO"]
    #         * self.interpolator.compute(
    #             function="mPORO",
    #             values=df["CBP"] - df["CBP_init"],
    #             regions=df["ROCKNUM"],
    #         )
    #     )
    #     df["LSPBNV"] = np.log1p(spb.astype(float) * df["NTG"] * df["VOLUME"])
    #     return df

    # def _add_bswat_over_bg(
    #     self, df: pd.DataFrame, new_col_name: str
    # ) -> pd.DataFrame:
    #     assert new_col_name == "BSWAT_BG"

    #     df["BSWAT_BG"] = df["BSWAT"] * self.interpolator.compute(
    #         function="1_BG",
    #         values=df["CBP"],
    #         regions=df["PVTNUM"],
    #     )
    #     return df

    # def _add_bkrg(self, df: pd.DataFrame, new_col_name: str) -> pd.DataFrame:
    #     assert new_col_name == "BKRG"

    #     df["BSGAS"] = 1 - df["BSWAT"]
    #     df.rename(columns={"BSWAT": "SW", "BSGAS": "SG"}, inplace=True)

    #     df["BKRG"] = BlockKrPhase(
    #         interpolator=self.interpolator, data=df
    #     ).bkr_phase(fluid="G", data=df)

    #     df.rename(columns={"SW": "BSWAT", "SG": "BSGAS"}, inplace=True)

    #     return df

    # def _add_bkrg_over_μg(
    #     self, df: pd.DataFrame, new_col_name: str
    # ) -> pd.DataFrame:
    #     assert new_col_name == "BKRG_μG"

    #     df["BSGAS"] = 1 - df["BSWAT"]
    #     df.rename(columns={"BSWAT": "SW", "BSGAS": "SG"}, inplace=True)

    #     df["BKRG_μG"] = BlockKrPhase(
    #         interpolator=self.interpolator, data=df
    #     ).bkr_phase(fluid="G", data=df) / (
    #         self.interpolator.compute(
    #             function="1_(BG*μG)",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #         / self.interpolator.compute(
    #             function="1_BG",
    #             values=df["CBP"],
    #             regions=df["PVTNUM"],
    #         )
    #     )
    #     df.rename(columns={"SW": "BSWAT", "SG": "BSGAS"}, inplace=True)

    #     return df

    def _add_delta_feature(
        self,
        dataset: Dataset,
        new_col_name: str,
        feature: str,
        fill_value: int,
        timestamp_idx: Optional[int] = None,
    ) -> None:
        """Creates a delta of a feature"""

        idx11, idx12 = dataset.perforation.features_idx[feature]
        idx21, idx22 = dataset.perforation.features_idx[new_col_name]

        X1 = dataset.perforation.features[idx11]
        X2 = dataset.perforation.features[idx21]

        if timestamp_idx is None:
            mask1 = slice(1, None)
            mask2 = slice(1, None)
            mask3 = slice(None, -1)
            X2[:, 0, :, idx22] = fill_value
        elif timestamp_idx == 0:
            X2[:, 0, :, idx22] = fill_value
            return
        else:
            mask1 = timestamp_idx
            mask2 = timestamp_idx
            mask3 = timestamp_idx - 1

        X2[:, mask1, :, idx22] = (
            X1[:, mask2, :, idx12] - X1[:, mask3, :, idx12]
        )

    def _add_log1p_feature(
        self,
        dataset: Dataset,
        new_col_name: str,
        feature: str,
        timestamp_idx: Optional[int] = None,
    ) -> None:
        """Creates a log1p of a feature"""

        idx11, idx12 = dataset.perforation.features_idx[feature]
        idx21, idx22 = dataset.perforation.features_idx[new_col_name]

        X1 = dataset.perforation.features[idx11]
        X2 = dataset.perforation.features[idx21]

        if timestamp_idx is None:
            mask = slice(None)
        else:
            mask = timestamp_idx

        X2[:, mask, :, idx22] = np.sign(X1[:, mask, :, idx12]) * np.log1p(
            np.abs(X1[:, mask, :, idx12])
        )

    #######################################################

    def _add_persistent_features(self, dataset: Dataset) -> None:
        """
        Add persistent features that remain constant across all timestamps.
        Persistent features are calculated once and applied globally.
        """
        if self.config.persistent_features_to_add is None:
            return

        features_idx = dataset.perforation.features_idx

        for cfg in self.config.persistent_features_to_add:

            if cfg.func is not None:
                getattr(self, cfg.func)(
                    dataset=dataset,
                    new_col_name=cfg.name,
                    feature=cfg.feature,
                    **cfg.func_kwargs,
                )
                continue

            idx11, idx12 = features_idx[cfg.feature]
            idx21, idx22 = features_idx[cfg.name]

            X1 = dataset.perforation.features[idx11]
            X2 = dataset.perforation.features[idx21]

            if cfg.groupby == ["well_id", "dt"]:
                values = dataset.mergers[("well", "perforation")](
                    dataset.mergers[("perforation", "well")](
                        X=X1[..., idx12], tidx=None, agg_type=cfg.agg
                    )
                )

            elif cfg.groupby == ["dt"]:
                values = getattr(self, cfg.agg)(
                    X1[..., idx12],
                    axis=1,
                    keepdims=True,
                )

            else:
                msg = f"Groupby '{cfg.groupby}' is not supported"
                logger.error(msg)
                raise RuntimeError(msg)

            X2[..., idx22] = values

    def _add_non_persistent_features(
        self,
        dataset: Dataset,
        timestamp_idx: Optional[int] = None,
        scenarios_mask: slice = slice(None),
    ) -> None:
        """
        Add non-persistent features that can vary across timestamps.
        Non-persistent features are recalculated for each timestamp,
        allowing for time-varying aggregations and transformations.
        """
        if self.config.non_persistent_features_to_add is None:
            return

        features_idx = dataset.perforation.features_idx

        tidx = slice(None) if timestamp_idx is None else timestamp_idx

        for cfg in self.config.non_persistent_features_to_add:

            if cfg.func is not None:
                getattr(self, cfg.func)(
                    dataset=dataset,
                    new_col_name=cfg.name,
                    feature=cfg.feature,
                    timestamp_idx=timestamp_idx,
                    **cfg.func_kwargs,
                )
                continue

            idx11, idx12 = features_idx[cfg.feature]
            idx21, idx22 = features_idx[cfg.name]

            X1 = dataset.perforation.features[idx11]
            X2 = dataset.perforation.features[idx21]

            if cfg.groupby == ["well_id", "dt"]:
                values = dataset.mergers[("well", "perforation")](
                    dataset.mergers[("perforation", "well")](
                        X=X1[..., scenarios_mask, idx12],
                        tidx=timestamp_idx,
                        agg_type=cfg.agg,
                    )
                )

            else:
                msg = f"Groupby '{cfg.groupby}' is not supported"
                logger.error(msg)
                raise RuntimeError(msg)

            X2[:, tidx, scenarios_mask, idx22] = values

    def _add_lag_features(
        self,
        dataset: Dataset,
        timestamp_idx: Optional[int] = None,
        scenarios_mask: slice = slice(None),
    ) -> None:

        if self.config.features_to_lag is None:
            return

        features_idx = dataset.perforation.features_idx

        for cfg in self.config.features_to_lag:

            if (timestamp_idx is not None) and cfg.is_persistent:
                continue

            for lag in cfg.lags:

                feat = f"{cfg.name}_lag_{lag}"

                idx11, idx12 = features_idx[cfg.name]
                idx21, idx22 = features_idx[feat]

                X1 = dataset.perforation.features[idx11]
                X2 = dataset.perforation.features[idx21]

                if timestamp_idx is None:
                    X2[:, lag:, scenarios_mask, idx22] = X1[
                        :, :-lag, scenarios_mask, idx12
                    ]
                    X2[:, :lag, scenarios_mask, idx22] = cfg.fill_value

                else:
                    X2[:, timestamp_idx, scenarios_mask, idx22] = (
                        cfg.fill_value
                        if timestamp_idx - lag < 0
                        else X1[:, timestamp_idx - lag, scenarios_mask, idx12]
                    )

    def _expand_features_buffer(
        self,
        dataset: Dataset,
        pos: int = 1,
        pos2: int = 2,
    ) -> None:
        """Expands features array so that new features can be added by accessing an existing array"""
        C, T, N, F = dataset.perforation.features[0].shape
        features, features2 = self.config.get_new_features()

        # detect new features
        features = [
            k for k in features if k not in dataset.perforation.features_idx
        ]
        features2 = [
            k for k in features2 if k not in dataset.perforation.features_idx
        ]

        # Expand the buffer
        for feats, p in ((features, pos), (features2, pos2)):
            c = len(feats)
            if c > 0:
                diff = p - len(dataset.perforation.features) + 1
                if diff > 0:
                    dataset.perforation.features.extend(
                        [None for _ in range(diff)]
                    )
                    dataset.perforation.features[p] = np.zeros(
                        (C, T, N, c),
                        dtype=np.float32,
                    )
                    dataset.perforation.features_names.extend(
                        [[] for _ in range(diff)]
                    )
                else:
                    dataset.perforation.features[p] = np.concatenate(
                        [
                            dataset.perforation.features[p],
                            np.zeros(
                                (C, T, N, c),
                                dtype=np.float32,
                            ),
                        ],
                        axis=-1,
                    )
                F = len(dataset.perforation.features_names[p])
                dataset.perforation.features_names[p].extend(feats)
                for f in feats:
                    dataset.perforation.features_idx[f] = (p, F)
                    F += 1

    def process(
        self,
        dataset_path: Path,
        output_dir: Path,
        verbose: bool = True,
    ) -> None:
        """
        Process perforation data for a specific scenario by adding features.

        Reads prepared data, adds persistent, non-persistent, and lag features,
        then saves the enhanced dataset to the output directory.

        Args:
            dataset_path (Path):
                Path to perforation data.
            output_dir (Path):
                Directory where the processed data with features will be saved.
            verbose (bool, optional):
                Whether to log detailed processing information.
        """

        output_dir.mkdir(exist_ok=True, parents=False)

        save_path = output_dir / "dataset.pkl"
        if save_path.exists():
            logger.info(f"Perforation data with added features already exists")
        else:

            if verbose:
                logger.info(f"Adding features for perf data  ...")

            # Read data

            dataset: Dataset = read_pkl(dataset_path)
            dataset.add_extra_data()

            pos = 1
            pos2 = 2

            self._expand_features_buffer(dataset=dataset, pos=pos, pos2=pos2)
            self._add_persistent_features(dataset=dataset)
            self._add_non_persistent_features(dataset=dataset)
            self._add_lag_features(dataset=dataset)

            if verbose:
                logger.info(f"Added features for perf data")

            # dataset.clear_extra_data()
            # save_pkl(data=dataset, path=save_path)

            # if verbose:
            #     logger.info(f"Saved perf data")

    def _execute(self) -> None:
        """
        Execute the feature engineering component's core logic.
        """
        self.process(
            dataset_path=self.config.raw_data_dir,
            output_dir=self._get_save_path(),
            verbose=self.config.verbose,
        )
