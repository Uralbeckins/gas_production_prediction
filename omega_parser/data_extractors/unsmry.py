"""
Class to extract either perforation or well data from parsed UNSMRY data.
"""

import re
from datetime import timedelta
from math import floor
from typing import *

import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ..data.block import BlockData
from ..data.simple import DTYPES_MAPPER, DataLevel, DType
from ..logger import logger

MAPPER = {
    "level_0": "dt",
    "NAMES": "well_id",
    "duplicate_id": "conn_id",
}


class UNSMRYDataExtractor:
    """
    Class to extract either perforation or well data from parsed UNSMRY data.
    """

    def _validate(
        self,
        data: Dict[DataLevel, pd.DataFrame],
        level_to_keywords: Dict[DataLevel, Dict[str, DType]],
    ) -> None:
        """
        Validates input data for extraction functions
        """

        if not isinstance(data, dict):
            msg = f"data must be Dict[str, pd.DataFrame], got {type(data)}"
            logger.error(msg)
            raise TypeError(msg)

        inv = [k.value for k in data if not isinstance(k, DataLevel)]
        if inv:
            msg = f"Found invalid keys in the data: {inv}. List of valid keys: {[v.value for v in list(DataLevel)]}"
            logger.error(msg)
            raise TypeError(msg)

        inv = [k for k, v in data.items() if not isinstance(v, pd.DataFrame)]
        if inv:
            msg = f"Found values in the data with not a pd.DataFrame dtype for the following keys: {inv}"
            logger.error(msg)
            raise TypeError(msg)

        if not isinstance(level_to_keywords, dict):
            msg = f"level_to_keywords must be Dict[str, List[str]], got {type(data)}"
            logger.error(msg)
            raise TypeError(msg)

        inv = [k.value for k in level_to_keywords if not isinstance(k, DataLevel)]
        if inv:
            msg = f"Found invalid keys in the level_to_keywords: {inv}. List of valid keys: {[v.value for v in list(DataLevel)]}"
            logger.error(msg)
            raise TypeError(msg)

        inv = [
            k
            for k, v in level_to_keywords.items()
            if not (
                isinstance(v, dict)
                and all(isinstance(v2, str) for v2 in v.keys())
                and all(isinstance(v2, DType) for v2 in v.values())
            )
        ]
        if inv:
            msg = f"Found values in the level_to_keywords with not a Dict[str, DType] dtype for the following keys: {inv}"
            logger.error(msg)
            raise TypeError(msg)

    def extract_data(
        self,
        data: Dict[DataLevel, pd.DataFrame],
        level_to_keywords: Dict[DataLevel, Dict[str, DType]],
        verbose: int = 1,
    ) -> Dict[DataLevel, Union[pd.DataFrame, BlockData]]:
        """
        Extracts data for requested levels and keywords from parsed UNSMRY data.
        Keywords must be from the level data.

        Args:
            data (Dict[DataLevel, pd.DataFrame]):
                Parsed UNSMRY data.
            level_to_keywords (Dict[DataLevel, Dict[str, DType]]):
                Maps a level to its keywords (with dtypes)

        Returns:
            Dict[DataLevel, Union[pd.DataFrame, BlockData]]:
                Extracted data.
        """
        self._validate(data, level_to_keywords)

        data_copy = {}

        pbar = tqdm(
            level_to_keywords.keys(),
            total=len(level_to_keywords),
            desc="Extracting data...",
        )

        for level in pbar:

            pbar.set_postfix({"level": level})

            # Determine data for what keywords to extract
            if len(level_to_keywords[level]) == 0:
                left_keywords = list(
                    set(data[level].columns.levels[0][1:])
                    - set(("DAY", "MONTH", "YEAR", "TIME"))
                )
            else:
                left_keywords = []

                for col in level_to_keywords[level]:
                    matches = [
                        k
                        for k in data[level].columns.levels[0]
                        if re.match(f"^{col}[^a-zA-Z]*$", k)
                    ]
                    if len(matches) == 0 and verbose >= 2:
                        msg = f"LEVEL={level} | Keyword {col} does not exist"
                        logger.warning(msg)
                    else:
                        left_keywords.extend(matches)

            if len(left_keywords) == 0 and verbose >= 1:
                logger.warning(f"LEVEL={level} | All specified keywords were not found")

            # Calculate the days timedelta
            dt = data[level][data[level].columns[0]].apply(
                lambda days: timedelta(seconds=(days - floor(days)) * 24 * 3600)
            )

            # Create a copy of parsed data with only necessary columns left
            cols = [col for col in data[level].columns if col[0] in left_keywords]
            data_copy[level]: pd.DataFrame = data[level][cols].copy()

            # Calculate the exact timestamps
            data_copy[level].index += dt

            # Process the block level separately
            if level.value == "block":
                n_ts = data_copy[level].shape[0]
                n_features = len(left_keywords)
                n_blocks = data_copy[level].shape[1] // n_features

                mask = ~(
                    pd.Series(data_copy[level].index.tolist())
                    .duplicated(keep="last")
                    .values
                )

                data_copy[level] = BlockData(
                    timestamps=np.array(data_copy[level].index.tolist())[mask].tolist(),
                    features=left_keywords,
                    values=data_copy[level].values.reshape(n_ts, n_features, n_blocks)[
                        mask
                    ],
                )

                continue

            # Process other levels in the same way
            stack_levels = ["NAMES"]
            if level.value in ("perforation_group", "perforation", "block"):
                stack_levels.append("duplicate_id")
            data_copy[level] = (
                data_copy[level]
                .stack(level=stack_levels)
                .reset_index()
                .rename(columns=MAPPER)
            )
            if level.value not in ("perforation_group", "perforation"):
                data_copy[level].columns = data_copy[level].columns.get_level_values(0)
            data_copy[level].columns.name = None
            for col in ["well_id", "conn_id"]:
                if col not in data_copy[level]:
                    continue
                data_copy[level][col] = data_copy[level][col].astype("string[pyarrow]")
            data_copy[level]["TIME"] = (
                (data_copy[level]["dt"] - data_copy[level]["dt"][0]).dt.total_seconds()
                / 3600
                / 24
            ).astype("float32")

            # Dropping duplicates
            subset = ["dt", "well_id"]
            if "conn_id" in data_copy[level]:
                subset.append("conn_id")
            data_copy[level].drop_duplicates(subset=subset, keep="last", inplace=True)

            # Postprocessing for specific levels
            if level.value == "field":
                data_copy[level].drop(
                    columns=["well_id", "conn_id"], inplace=True, errors="ignore"
                )
            if level.value in ("region", "group"):
                data_copy[level].drop(
                    columns=["conn_id"], inplace=True, errors="ignore"
                )
                data_copy[level].rename(
                    columns={"well_id": f"{level.value}_id"}, inplace=True
                )
            if level.value == "block":
                data_copy[level].rename(
                    columns={"conn_id": f"{level.value}_id"}, inplace=True
                )

            # dtype adjustments
            for col, dtype in level_to_keywords[level].items():
                if col not in data_copy[level]:
                    continue
                data_copy[level][col] = data_copy[level][col].astype(
                    DTYPES_MAPPER[dtype]
                )

        return data_copy
