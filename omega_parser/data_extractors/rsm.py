"""
Class to extract either perforation or well data from parsed RSM data.
"""

import re
from datetime import timedelta
from math import floor
from typing import *

import pandas as pd

from ..logger import logger


class RSMDataExtractor:
    """
    Class to extract either perforation or well data from parsed RSM data.
    """

    def _validate(
        self,
        data: pd.DataFrame,
        keywords: List[str],
    ) -> None:
        """
        Validates input data for extraction functions
        """

        if not isinstance(data, pd.DataFrame):
            msg = f"data must be pd.DataFrame, got {type(data)}"
            logger.error(msg)
            raise TypeError(msg)

        if not (
            isinstance(keywords, list) and all(isinstance(v, str) for v in keywords)
        ):
            msg = f"keywords must be List[str]"
            logger.error(msg)
            raise TypeError(msg)

        value = ("TIME", "DAYS", "", "", 0)
        if data.columns[0] != value:
            msg = f"First column must be {value}, got {data.columns[0]}"
            logger.error(msg)
            raise ValueError(msg)

    def _keep_last_duplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Keeps only the last duplicated columns in the dataframe

        Args:
            df (pd.DataFrame):
                Input dataframe

        Returns:
            pd.DataFrame:
                DataFrame with only last duplicated columns kept
        """

        max_dup = {}

        # Iterate through each column in the MultiIndex
        for col in df.columns:
            group_key = col[:-1]  # All levels except the last
            dup_id = col[-1]  # Last level (duplicate_id)

            # Update the maximum duplicate_id for the group
            if group_key in max_dup:
                if dup_id > max_dup[group_key]:
                    max_dup[group_key] = dup_id
            else:
                max_dup[group_key] = dup_id

        # Create a boolean mask for columns to keep
        keep_mask = [
            col[-1]
            == max_dup[col[:-1]]  # Check if duplicate_id is the max for its group
            for col in df.columns
        ]

        # Filter columns via mask
        df = df.loc[:, keep_mask]

        # Drop the redundant duplicate_id level
        df = df.droplevel(["duplicate_id"], axis=1)

        return df

    def extract_well_data(
        self,
        data: pd.DataFrame,
        keywords: List[str],
    ) -> pd.DataFrame:
        """
        Extracts well data for given keywords from parsed RSM data.
        Keywords must be about well data.

        Args:
            data (pd.DataFrame):
                Parsed RSM data.
            keywords (List[str]):
                List of keywords

        Returns:
            pd.DataFrame:
                Extracted well data.
        """

        self._validate(data, keywords)

        fields = data.columns.levels[0]

        left_keywords = []
        for col in keywords:
            matches = [k for k in fields if re.match(f"^{col}[^a-zA-Z]*$", k)]
            if len(matches) == 0:
                msg = f"Keyword {col} does not exist"
                logger.warning(msg)
            else:
                left_keywords.extend(matches)

        if len(left_keywords) == 0:
            logger.warning("All of the specified keywords were not found")
            return

        cols = [col for col in data.columns if col[0] in left_keywords]

        data_copy = data[cols].copy()

        data_copy.index += data[data.columns[0]].apply(
            lambda days: timedelta(seconds=(days - floor(days)) * 24 * 3600)
        )

        data_copy = self._keep_last_duplicate(df=data_copy)

        data_copy = data_copy.droplevel(["unit", "fipnum"], axis=1)

        data_copy = data_copy.stack(level=["object"], future_stack=True)

        data_copy.columns.name = None

        data_copy.reset_index(level=[-1], inplace=True)
        data_copy.rename(columns={"object": "well_id"}, inplace=True)

        data_copy.reset_index(inplace=True)
        if data_copy.columns[0] != "dt":
            data_copy.rename(columns={data_copy.columns[0]: "dt"}, inplace=True)

        data_copy["dt"] = pd.to_datetime(data_copy["dt"])
        data_copy["well_id"] = data_copy["well_id"].astype(str)
        data_copy.sort_values(by=["well_id", "dt"], inplace=True)
        data_copy.set_index(["dt", "well_id"], inplace=True)

        return data_copy

    def extract_perforation_data(
        self,
        data: pd.DataFrame,
        keywords: List[str],
    ) -> pd.DataFrame:
        """
        Extracts perforation data for given keywords from parsed RSM data.
        Keywords must be about perforation data.

        Args:
            data (pd.DataFrame):
                Parsed RSM data.
            keywords (List[str]):
                List of keywords

        Returns:
            pd.DataFrame:
                Extracted perforation data.
        """

        self._validate(data, keywords)

        fields = data.columns.levels[0]

        left_keywords = []
        for col in keywords:
            matches = [k for k in fields if re.match(f"^{col}[^a-zA-Z]*$", k)]
            if len(matches) == 0:
                msg = f"Keyword {col} does not exist"
                logger.warning(msg)
            else:
                left_keywords.extend(matches)

        if len(left_keywords) == 0:
            logger.warning("All of the specified keywords were not found")
            return

        cols = [col for col in data.columns if col[0] in left_keywords]

        data_copy = data[cols].copy()

        data_copy.index += data[data.columns[0]].apply(
            lambda days: timedelta(seconds=(days - floor(days)) * 24 * 3600)
        )

        data_copy = self._keep_last_duplicate(df=data_copy)

        data_copy = data_copy.droplevel(["unit"], axis=1)

        data_copy = data_copy.stack(level=["fipnum", "object"], future_stack=True)

        data_copy.columns.name = None

        data_copy.reset_index(level=[-2, -1], inplace=True)
        data_copy.rename(columns={"object": "well_id"}, inplace=True)

        data_copy[["perf_I", "perf_J", "perf_K"]] = (
            data_copy["fipnum"].str.split("/", expand=True).astype(int)
        )
        del data_copy["fipnum"]

        data_copy = data_copy.reset_index()
        if data_copy.columns[0] != "dt":
            data_copy.rename(columns={data_copy.columns[0]: "dt"}, inplace=True)

        data_copy["dt"] = pd.to_datetime(data_copy["dt"])
        data_copy["well_id"] = data_copy["well_id"].astype(str)

        data_copy.sort_values(
            by=["dt", "well_id", "perf_I", "perf_J", "perf_K"], inplace=True
        )
        data_copy.set_index(
            ["dt", "well_id", "perf_I", "perf_J", "perf_K"], inplace=True
        )

        return data_copy

    def extract_region_data(
        self,
        data: pd.DataFrame,
        keywords: List[str],
    ) -> pd.DataFrame:
        """
        Extracts region data for given keywords from parsed RSM data.
        Keywords must be about region data.

        Args:
            data (pd.DataFrame):
                Parsed RSM data.
            keywords (List[str]):
                List of keywords

        Returns:
            pd.DataFrame:
                Extracted region data.
        """

        self._validate(data, keywords)

        fields = data.columns.levels[0]

        left_keywords = []
        for col in keywords:
            matches = [k for k in fields if re.match(f"^{col}[^a-zA-Z]*$", k)]
            if len(matches) == 0:
                msg = f"Keyword {col} does not exist"
                logger.warning(msg)
            else:
                left_keywords.extend(matches)

        if len(left_keywords) == 0:
            logger.warning("All of the specified keywords were not found")
            return

        cols = [col for col in data.columns if col[0] in left_keywords]

        data_copy = data[cols].copy()

        data_copy.index += data[data.columns[0]].apply(
            lambda days: timedelta(seconds=(days - floor(days)) * 24 * 3600)
        )

        data_copy = self._keep_last_duplicate(df=data_copy)

        data_copy = data_copy.droplevel(["unit"], axis=1)

        data_copy = data_copy.stack(level=["fipnum", "object"], future_stack=True)

        data_copy.columns.name = None

        data_copy.reset_index(level=[-2, -1], inplace=True)
        data_copy.rename(columns={"object": "region_id"}, inplace=True)

        data_copy["FIPNUM"] = data_copy["fipnum"].apply(
            lambda x: x.split("/")[0] if x is not None and len(x) > 0 else None
        )
        del data_copy["fipnum"]

        data_copy = data_copy.reset_index()
        if data_copy.columns[0] != "dt":
            data_copy.rename(columns={data_copy.columns[0]: "dt"}, inplace=True)

        data_copy["dt"] = pd.to_datetime(data_copy["dt"])

        data_copy.sort_values(by=["dt", "region_id", "FIPNUM"], inplace=True)
        data_copy.set_index(["dt", "region_id", "FIPNUM"], inplace=True)

        return data_copy
