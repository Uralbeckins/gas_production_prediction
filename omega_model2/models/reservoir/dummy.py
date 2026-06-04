import numpy as np
from numpy.typing import NDArray
from typing import Optional

from omega_parser.data.dataset import Dataset


class DummyModel:
    def __init__(
        self,
        target: str,
        mape_error: float,
        lower: Optional[bool] = None,
        random: bool = False,
        seed: Optional[int] = None,
        increasing_over_time: bool = False,
    ) -> None:
        if mape_error < 0:
            raise ValueError("mape_error must be >= 0")

        if lower is None and not random:
            raise ValueError("When lower is None, random must be True.")

        self.target = target
        self.mape_error = mape_error
        self.lower = lower
        self.random = random
        self.increasing_over_time = increasing_over_time
        self.rng = np.random.RandomState(seed)

    def _get_current_error(
        self,
        timestamp_idx: int,
        total_timestamps: int,
        start_timestamp_idx: Optional[int],
    ) -> float:
        """
        Returns the error percentage for the current timestamp.

        If increasing_over_time=False:
            returns self.mape_error

        If increasing_over_time=True:
            linearly increases from 0 at start_timestamp_idx
            to self.mape_error at the last timestamp.
        """
        if not self.increasing_over_time:
            return self.mape_error

        start_idx = 0 if start_timestamp_idx is None else start_timestamp_idx
        end_idx = total_timestamps - 1

        if not (0 <= start_idx < total_timestamps):
            raise ValueError(
                f"start_timestamp_idx must be in [0, {total_timestamps - 1}], "
                f"got {start_idx}."
            )

        if not (0 <= timestamp_idx < total_timestamps):
            raise ValueError(
                f"timestamp_idx must be in [0, {total_timestamps - 1}], "
                f"got {timestamp_idx}."
            )

        if timestamp_idx < start_idx:
            raise ValueError(
                f"timestamp_idx ({timestamp_idx}) must be >= "
                f"start_timestamp_idx ({start_idx}) when "
                f"increasing_over_time=True."
            )

        span = end_idx - start_idx

        if span <= 0:
            return 0.0

        progress = (timestamp_idx - start_idx) / span
        progress = np.clip(progress, 0.0, 1.0)

        return self.mape_error * progress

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

        current_mape_error = self._get_current_error(
            timestamp_idx=timestamp_idx,
            total_timestamps=T,
            start_timestamp_idx=start_timestamp_idx,
        )
        error_scale = current_mape_error / 100.0

        if self.lower is not None:
            if self.random:
                delta = self.rng.uniform(0, 1, (C, N)) * error_scale
            else:
                delta = error_scale

            if self.lower:
                factor = 1 - delta
            else:
                factor = 1 + delta

        else:
            # lower=None means random positive or negative deviation
            delta = self.rng.uniform(-1, 1, (C, N)) * error_scale
            factor = 1 + delta

        X[:, timestamp_idx] = X[:, timestamp_idx] * factor
