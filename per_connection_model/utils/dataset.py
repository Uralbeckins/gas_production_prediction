from typing import *
from pathlib import Path

from numpy.typing import NDArray
import numpy as np
import pandas as pd
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl

from ..components.feature_engineering import FeatureEngineeringComponent


def prepare_dataset(
    path: Path,
    pos: int,
    pos2: int,
    fe_component_config: Dict[str, Any],
    features_set: Optional[List[str]] = None,
    conn_ids: Optional[NDArray] = None,
    conn_ids_to_exclude: Optional[NDArray] = None,
) -> Tuple:

    # Reload dataset for this worker to ensure isolation
    dataset: Dataset = read_pkl(path)
    dataset.add_extra_data()

    # Re-apply feature engineering with worker-local config
    fe = FeatureEngineeringComponent(config=fe_component_config)
    if features_set is not None:
        fe.config.filter_config(features_set)
    fe._expand_features_buffer(dataset, pos=pos, pos2=pos2)
    fe._add_persistent_features(dataset)
    fe._add_non_persistent_features(dataset)
    fe._add_lag_features(dataset)

    scenarios = dataset.scenarios
    timestamps = dataset.perforation.metadata.primary.dt
    target_idx = dataset.perforation.features_idx[fe.config.target]

    start_timestamp_idx = timestamps.index(fe.config.start_timestamp)
    actual_start_timestamp_idx = timestamps.index(
        fe.config.actual_start_timestamp
    )
    train_mask = fe.config.get_subset_mask(scenarios, "train")
    val_mask = fe.config.get_subset_mask(scenarios, "train + val")
    features_to_scale = fe.config.get_features_to_scale()

    if conn_ids is None:
        conn_mask = slice(None)
    elif len(conn_ids) > 0:
        conn_mask = conn_ids
    else:
        conn_mask = np.ones(
            dataset.perforation.features[pos].shape[0], dtype=np.bool_
        )
        conn_mask[conn_ids_to_exclude] = False
        conn_ids = np.where(conn_mask)[0]

    # Keep only train-validation scenarios
    for i in range(len(dataset.perforation.features)):
        if dataset.perforation.features[i] is None:
            continue
        dataset.perforation.features[i] = dataset.perforation.features[i][
            conn_mask, :, val_mask, :
        ]
    dataset.perforation.metadata.group_to_scenarios_mask = (
        dataset.perforation.metadata.group_to_scenarios_mask[
            conn_mask, val_mask
        ]
    )
    dataset.scenarios = dataset.scenarios[val_mask]
    if conn_ids is not None:
        dataset.clear_extra_data()

        for k in dataset.perforation.metadata.extra:
            dataset.perforation.metadata.extra[k] = (
                dataset.perforation.metadata.extra[k][conn_mask]
            )
        dataset.add_extra_data()

    # Evaluation timestamps mask
    eval_time_mask = np.array(
        [
            k in pd.date_range(**fe.config.evaluation_timestamps.model_dump())
            for k in timestamps
        ],
        dtype=np.bool_,
    )

    return (
        dataset,
        fe,
        conn_ids,
        start_timestamp_idx,
        actual_start_timestamp_idx,
        eval_time_mask,
        train_mask,
        # Y,
        features_to_scale,
    )
