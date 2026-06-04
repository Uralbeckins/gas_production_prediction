from datetime import datetime
from functools import partial
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl
from tqdm.std import tqdm

from ..logger import logger
from ..models import *
from ..settings import MultiModelManagerConfig
from ..utils.eval import EvaluationComponent
from ..utils.io import read_yaml

INFLOW_POS = 1
AUXILIARY_FEATURES_POS = 2
FEATURES_POS = 3
DEVICE = "NECUDA"
G = 0.0000980665
TARGETS = ["CBP", "BSWAT"]


class MultiModelManager:
    """
    Implementation of a multi model manager which is built
    for managing all the models that are used in the forecasting
    process on the field.
    """

    def __init__(self, config: MultiModelManagerConfig) -> None:
        """
        Initializes the MultiModelManager.

        Args:
            config (MultiModelManagerConfig):
                Config data
        """

        logger.info("==========> [MultiModelManager] Initializing")
        self.config = config
        self.eval = EvaluationComponent(
            config=self.config.eval_config.model_dump()
        )
        self._load_data()
        self._load_model_data()
        logger.info("<========== [MultiModelManager] Initialization completed")

    ###################################################################################
    ### Extra initialization functions

    def _load_data(self) -> None:

        logger.info("Loading scenarios data ...")
        self.dataset: Dataset = read_pkl(self.config.dataset_path)
        # self.dataset: Dataset = Dataset.from_configs_paths(
        #     **self.config.dataset_path_config.model_dump()
        # )
        self.dataset.add_extra_data()
        logger.info("Scenarios data has been loaded")

    def _load_model_data(self) -> None:
        """
        Initialization of model data:
        - Reservoir Model
        - Inflow Model
        - Network Model (TODO)

        Each model must be trained eariler and saved if the training is
        required
        """

        if self.config.enable_reservoir_model:
            logger.info("[Reservoir Model] Initializing ...")
            self.reservoir_model = ReservoirModelManager(
                auxiliary_features_pos=AUXILIARY_FEATURES_POS,
                features_pos=FEATURES_POS,
                extra_config=self.config.reservoir_model_config,
            )
            logger.info("[Reservoir Model] Initialization completed")
        else:
            logger.warning(
                "[Reservoir Model] Model will not be used since enable_reservoir_model=False"
            )

        if self.config.enable_inflow_model:
            logger.info("[Inflow Model] Initializing ...")
            self.inflow_model: List[Inflow] = [
                Inflow(
                    tables=self.dataset.persistent_data.forecast.PROPS,
                    device=DEVICE,
                    cumsum_func=partial(
                        self.dataset.mergers[("perforation", "well")],
                        tidx=None,
                        agg_type="cumsum",
                    ),
                )
                for _ in range(len(self.dataset.scenarios))
            ]
            logger.info("[Inflow Model] Initialization completed")
        else:
            logger.warning(
                "[Inflow Model] Model will not be used since enable_inflow_model=False"
            )

        logger.info("[Network Model] Not implemented")

    ###################################################################################
    ### Auxiliary functions for forecasting

    def _step(self, timestamp_idx: int, start_timestamp_idx: int) -> None:
        """
        Forecasts for a single timestamp.
        The models are applied in the following order:

        1. Reservoir Model:
            Predicts CBP and BSWAT for each connection
        2. Inflow Model:
            Precomputes CTFACROC*BKRP for each phase
        3. Inflow Model:
            Computes CGPR, CWPR via known WBHP (from TNavigator)

        When the development of the Network Model finishes,
        step 3 would be different:

        3. Network & Inflow Models:
            Performs balancing and yields WBHP, CGPR, CWPR for each connection

        """

        if self.config.enable_reservoir_model:

            # Reservoir model -> CBP, BSWAT
            self.reservoir_model.predict(
                dataset=self.dataset,
                timestamp_idx=timestamp_idx,
                start_timestamp_idx=start_timestamp_idx,
            )

        if self.config.enable_inflow_model:

            features_idx = self.dataset.perforation.features_idx
            self.dataset.perforation.features[features_idx["BSGAS"][0]][
                :, timestamp_idx, :, features_idx["BSGAS"][1]
            ] = (
                1
                - self.dataset.perforation.features[features_idx["BSWAT"][0]][
                    :, timestamp_idx, :, features_idx["BSWAT"][1]
                ]
            )

            for i in range(len(self.dataset.scenarios)):

                self.inflow_model[i].preprocessing(
                    conn_data={
                        k: v[..., i] for k, v in self._conn_view.items()
                    },
                    const_data=self.dataset.perforation.metadata.extra,
                    time_idx=timestamp_idx,
                )
                self.inflow_model[i].compute_cgpr_cwpr(
                    data={k: v[..., i] for k, v in self._conn_view.items()},
                    const_data=self.dataset.perforation.metadata.extra,
                    time_idx=timestamp_idx,
                )

        self._post_processing(timestamp_idx=timestamp_idx)

    def _post_processing(self, timestamp_idx: int) -> None:

        if self.config.enable_inflow_model:

            for p in ("G", "W", "O"):

                prod = f"C{p}PR_INFLOW"
                cum_prod = f"C{p}PT_INFLOW"
                dcum_prod = f"d{cum_prod}"

                # Calculate delta in cumulative production
                features = self.dataset.perforation.features
                features_idx = self.dataset.perforation.features_idx

                if prod not in features_idx:
                    continue

                features[features_idx[dcum_prod][0]][
                    :, timestamp_idx, :, features_idx[dcum_prod][1]
                ] = (
                    features[features_idx[prod][0]][
                        :, timestamp_idx, :, features_idx[prod][1]
                    ]
                    * features[features_idx["WGEFF"][0]][
                        :, timestamp_idx, :, features_idx["WGEFF"][1]
                    ]
                    * features[features_idx["DTIME"][0]][
                        :, timestamp_idx, :, features_idx["DTIME"][1]
                    ]
                )

                # Calculate cumulative production
                features[features_idx[cum_prod][0]][
                    :, timestamp_idx, :, features_idx[cum_prod][1]
                ] = (
                    features[features_idx[cum_prod][0]][
                        :, timestamp_idx - 1, :, features_idx[cum_prod][1]
                    ]
                    + features[features_idx[dcum_prod][0]][
                        :, timestamp_idx, :, features_idx[dcum_prod][1]
                    ]
                )

    ###################################################################################
    ### Main functions

    def prepare_data(self) -> None:
        """
        Prepares parsed TNavigator data to be ready for forecasting
        """

        logger.info(
            f"==========> [MultiModelManager] Preparing tnav data for forecasting ..."
        )

        # Reservoir model related preps
        if self.config.enable_reservoir_model:
            logger.info("[Reservoir Model] Preparing model and data ...")
            self.reservoir_model.prepare_data(dataset=self.dataset)
            logger.info("[Reservoir Model] Preparation completed")

        self._default_preparation(self.dataset)

        # Inflow model related preps
        if self.config.enable_inflow_model:
            logger.info("[Inflow Model] Preparing model and data ...")

            # Expanding the buffer
            logger.info("Expanding features buffer ...")

            features = self.dataset.perforation.features
            C, T, N, F = features[0].shape
            n_new = 4 + 1 + 1 + 1 + 23
            if INFLOW_POS + 1 > len(features):
                diff = INFLOW_POS + 1 - len(features)
                features.extend([None for _ in range(diff)])
            if features[INFLOW_POS] is None:
                features[INFLOW_POS] = np.zeros(
                    (C, T, N, n_new), dtype=np.float32
                )
            else:
                features[INFLOW_POS] = np.concatenate(
                    [
                        features[INFLOW_POS],
                        np.zeros((C, T, N, n_new), dtype=np.float32),
                    ],
                    axis=-1,
                )
            features = self.dataset.perforation.features
            features_names = self.dataset.perforation.features_names[
                INFLOW_POS
            ]
            features_idx = self.dataset.perforation.features_idx

            # Calculate extra columns
            logger.info("Calculating extra columns ...")

            ### I. Creating a backup for CGPR, CWPR, CGPT, CWPT
            for k in ["CGPR", "CWPR", "CGPT", "CWPT"]:
                col = f"{k}_INFLOW"
                fidx = len(features_names)
                features[INFLOW_POS][..., fidx] = features[features_idx[k][0]][
                    ..., features_idx[k][1]
                ].copy()
                features_idx[col] = (INFLOW_POS, fidx)
                features_names.append(col)

            ### II. Calculating "ln(2*CEFR/CDIAM)+CSKIN"
            col = "ln(2*CEFR/CDIAM)+CSKIN"
            fidx = len(features_names)
            features[INFLOW_POS][..., fidx] = (
                np.log(
                    2
                    * features[features_idx["CEFR"][0]][
                        ..., features_idx["CEFR"][1]
                    ]
                    / np.where(
                        features[features_idx["CDIAM"][0]][
                            ..., features_idx["CDIAM"][1]
                        ]
                        != 0,
                        features[features_idx["CDIAM"][0]][
                            ..., features_idx["CDIAM"][1]
                        ],
                        1,
                    )
                )
                + features[features_idx["CSKIN"][0]][
                    ..., features_idx["CSKIN"][1]
                ]
            )
            features_idx[col] = (INFLOW_POS, fidx)
            features_names.append(col)

            ### III. Calculating DTIME
            col = "DTIME"
            fidx = len(features_names)
            features[INFLOW_POS][..., fidx] = np.broadcast_to(
                (
                    pd.Series(self.dataset.perforation.metadata.primary.dt)
                    .diff()
                    .dt.days.fillna(0)
                    .to_numpy(dtype=np.float32)
                )[None, :, None],
                (C, T, N),
            )
            features_idx[col] = (INFLOW_POS, fidx)
            features_names.append(col)

            ### IV. Calculating BSGAS
            col = "BSGAS"
            fidx = len(features_names)
            features[INFLOW_POS][..., fidx] = (
                1
                - features[features_idx["BSWAT"][0]][
                    ..., features_idx["BSWAT"][1]
                ]
            )
            features_idx[col] = (INFLOW_POS, fidx)
            features_names.append(col)

            ### V. Reserving space for inflow model features
            cols = [
                "dCGPT_INFLOW",
                "dCWPT_INFLOW",
                "CBP_PRED_INFLOW",
                "CRTMULT",
                "CTFACROC",
                "CPR",
                "CCDEN",
                "BKRG",
                "BKRW",
                "CDRD",
                "1/BW(CBP)",
                "μW(CBP)",
                "UP_SUM",
                "INTEGRAL",
                "CTFACROC*BKRG",
                "CTFACROC*BKRW/(BW(CBP)*μW(CBP))",
                "CGPR_INFLOW",
                "CWPR_INFLOW",
                "CPR_CCDEN",
                "1/BG(CPR_CCDEN)",
                "BW(CPR_CCDEN)",
                "CGPR_CUM",
                "CWPR_CUM",
            ]
            for col in cols:
                features_idx[col] = (INFLOW_POS, len(features_names))
                features_names.append(col)

            ### VI. Calculating FIRST_CONN
            starts = np.sort(
                np.unique(
                    self.dataset.perforation.metadata.extra["well_id"],
                    return_index=True,
                )[1]
            )
            self.dataset.perforation.metadata.extra["FIRST_CONN"] = (
                self.dataset.mergers[("well", "perforation")](starts)
            )

            ### VII. Uploading CBP_init
            indices = list(
                zip(
                    self.dataset.perforation.metadata.extra["I"],
                    self.dataset.perforation.metadata.extra["J"],
                    self.dataset.perforation.metadata.extra["K"],
                )
            )
            self.dataset.perforation.metadata.extra["CBP_INIT"] = (
                pd.read_parquet(self.config.cbp_init_path)
                .set_index(["I", "J", "K"])
                .loc[indices]["CBP_init"]
                .values
            )

            ### VIII. Calculating WGDN & WWDN
            W = len(self.dataset.well.metadata.primary.well_id)
            self.dataset.well.metadata.extra["WGDN"] = (
                1.22
                * self.dataset.persistent_data.forecast.PROPS["GRAVITY"][
                    "gas_relative_density"
                ].item()
                * np.ones(W, dtype=np.float32)
            )
            self.dataset.well.metadata.extra["WWDN"] = (
                1000
                * self.dataset.persistent_data.forecast.PROPS["GRAVITY"][
                    "water_relative_density"
                ].item()
                * np.ones(W, dtype=np.float32)
            )

            ### IX. Moving constant data from blocks to perforations
            merger = self.dataset.mergers[("block", "perforation")]
            for col in [
                "SWL",
                "SWCR",
                "SGL",
                "SGCR",
                "SGU",
                "SWU",
                "KRG",
                "KRGR",
                "KRW",
                "KRWR",
                "Z",
            ]:
                self.dataset.perforation.metadata.extra[col] = merger(
                    self.dataset.block.metadata.extra[col]
                )

            ### X. Moving constant data from wells to perforations
            merger = self.dataset.mergers[("well", "perforation")]
            for col in ["WGDN", "WWDN"]:
                self.dataset.perforation.metadata.extra[col] = merger(
                    self.dataset.well.metadata.extra[col]
                )

            ### XI. Calculating CPHT_GH
            Z = self.dataset.perforation.metadata.extra["Z"]
            WBHRD = self.dataset.mergers[("well", "perforation")](
                self.dataset.well.features[
                    self.dataset.well.features_idx["WBHRD"][0]
                ][:, -1, -1, self.dataset.well.features_idx["WBHRD"][1]]
            )
            mask = np.zeros(C, dtype=np.bool_)
            mask[starts] = True
            self.dataset.perforation.metadata.extra["CPHT_GH"] = G * np.where(
                mask, Z - WBHRD, np.diff(Z, prepend=0)
            )

            self._conn_view = {
                k: self.dataset.perforation.features[a][..., b]
                for k, (a, b) in self.dataset.perforation.features_idx.items()
            }

            # Applying INFLOW preps
            logger.info("Applying inflow model inner preparations ...")

            start_timestamp_idx = (
                self.dataset.perforation.metadata.primary.dt.index(
                    self.config.start_timestamp
                )
            )
            for i in range(N):
                self.inflow_model[i].prepare_data(
                    conn_data={
                        k: v[..., i] for k, v in self._conn_view.items()
                    },
                    const_data=self.dataset.perforation.metadata.extra,
                    time_idx=start_timestamp_idx,
                )

            logger.info("[Inflow Model] Preparation completed")

        ### Remove block data extra metadata completely
        self.dataset.block.metadata.extra = {}

        logger.info(f"<========== [MultiModelManager] Preparation completed")

    @staticmethod
    def _default_preparation(dataset: Dataset) -> None:

        # Expand features buffer
        pos = dataset.perforation.features_idx["CBP"][0]
        C, T, N, F = dataset.perforation.features[pos].shape
        n_new = 2
        dataset.perforation.features[pos] = np.concatenate(
            [
                dataset.perforation.features[pos],
                np.zeros((C, T, N, n_new), dtype=np.float32),
            ],
            axis=-1,
        )
        X = dataset.perforation.features[pos]
        features_names = dataset.perforation.features_names[pos]
        features_idx = dataset.perforation.features_idx

        # Create a backup for target columns
        for k in TARGETS:
            col = f"{k}_TNAV"
            fidx = features_idx[k][1]
            fidx2 = len(features_names)
            X[..., fidx2] = X[..., fidx].copy()
            features_idx[col] = (0, fidx2)
            features_names.append(col)

    def forecast(self) -> None:
        """Forecasts for each forecasting timestamp"""
        logger.info(
            f"==========> [MultiModelManager] Starting forecasting ..."
        )

        timestamps = self.dataset.perforation.metadata.primary.dt
        start_timestamp_idx = timestamps.index(self.config.start_timestamp)
        end_timestamp_idx = len(timestamps)
        iterator = tqdm(
            range(start_timestamp_idx, end_timestamp_idx),
            desc="Forecasting for each timestamp",
            leave=True,
        )
        for timestamp_idx in iterator:
            iterator.set_postfix({"timestamp": timestamps[timestamp_idx]})
            self._step(
                timestamp_idx=timestamp_idx,
                start_timestamp_idx=start_timestamp_idx,
            )
        logger.info(f"<========== [MultiModelManager] Forecasting completed")

    ###################################################################################
    ### Class initialization functions

    @classmethod
    def from_config_file(cls, path: Path) -> "MultiModelManager":
        """
        Initialization of the MultiModelManager via a path
        to the .yaml file with the config data

        Args:
            path (Path):
                Path to a .yaml file with the config data

        Returns:
            MultiModelManager:
                Intialized MultiModelManager
        """
        config = MultiModelManagerConfig(
            **read_yaml(path=path, verbose=True)["multi_model_manager_config"]
        )
        return cls(config=config)
