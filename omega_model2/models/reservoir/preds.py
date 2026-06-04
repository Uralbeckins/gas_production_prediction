import numpy as np
from numpy.typing import NDArray
from typing import Optional
from pathlib import Path

from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl


class FromPredictionsModel:
    def __init__(
        self,
        target: str,
        preds_path: str,
    ) -> None:

        self.target = target
        self.preds = read_pkl(preds_path)

    def predict_single_timestamp(
        self,
        dataset: Dataset,
        timestamp_idx: int,
        start_timestamp_idx: Optional[int] = None,
        pos2: Optional[int] = None,
        fmask: Optional[NDArray] = None,
    ) -> None:
        target_idx = dataset.perforation.features_idx[self.target]
        X = dataset.perforation.features[target_idx[0]][..., target_idx[1]]
        C, T, N = X.shape

        X[:, timestamp_idx] = self.preds[:, timestamp_idx].copy()
