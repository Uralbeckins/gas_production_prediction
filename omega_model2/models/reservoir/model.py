from typing import *

import numpy as np
from omega_parser.data.dataset import Dataset
from per_connection_model.models.reservoir import ReservoirModel
from per_connection_model.utils.common import read_pkl

from ...settings import ReservoirModelConfig
from .dummy import DummyModel
from .preds import FromPredictionsModel

TARGETS = ["BSWAT", "CBP"]


class ReservoirModelManager:

    def __init__(
        self,
        auxiliary_features_pos: int,
        features_pos: Dict[Literal["CBP", "BSWAT"], int],
        extra_config: Dict[Literal["CBP", "BSWAT"], ReservoirModelConfig],
    ) -> None:

        self.auxiliary_features_pos = auxiliary_features_pos
        self.features_pos = features_pos

        self.model = {}
        for k in ["CBP", "BSWAT"]:
            if extra_config[k].model_type == "LR":
                self.model[k] = read_pkl(extra_config[k].model_path)
            elif extra_config[k].model_type == "DUMMY":
                self.model[k] = DummyModel(
                    target=k, **extra_config[k].ml_model_config
                )
            elif extra_config[k].model_type == "PREDS":
                self.model[k] = FromPredictionsModel(
                    target=k, **extra_config[k].ml_model_config
                )

    def prepare_data(self, dataset: Dataset) -> None:

        for k in self.model:
            if not isinstance(self.model[k], ReservoirModel):
                continue
            self.model[k].fe_component._expand_features_buffer(
                dataset=dataset,
                pos=self.auxiliary_features_pos,
                pos2=self.features_pos,
            )
            self.model[k].fe_component._add_persistent_features(dataset)
            self.model[k].fe_component._add_non_persistent_features(dataset)
            self.model[k].fe_component._add_lag_features(dataset)

        self.fmask = {}
        for k in self.model:
            if isinstance(self.model[k], ReservoirModel):
                self.fmask[k] = np.array(
                    [
                        dataset.perforation.features_idx[k][1]
                        for k in self.model[k]._features_names_in
                    ],
                    dtype=np.uint16,
                )
            else:
                self.fmask[k] = None

    def predict(
        self,
        dataset: Dataset,
        timestamp_idx: int,
        start_timestamp_idx: int,
    ) -> None:

        for k in self.model:
            self.model[k].predict_single_timestamp(
                dataset=dataset,
                timestamp_idx=timestamp_idx,
                start_timestamp_idx=start_timestamp_idx,
                pos2=self.features_pos,
                fmask=self.fmask[k],
            )
