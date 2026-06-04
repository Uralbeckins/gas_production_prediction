"""Utilities for ContextManager when SCHEDULE section is processed"""

from typing import *

import numpy as np
import pandas as pd

from ..logger import logger
from .common import Path, masks_union, save_pkl
from .constant import βC


def calculate_cefr(df: pd.DataFrame) -> None:
    """
    Calculates CEFR for each perforation in the dataframe.
    It is required that CTFAC, CEKH, CDIAM and CSKIN are
    known. The dataframe is modified in-place.

    Args:
        df (pd.DataFrame):
            Dataframe with perforation data.
    """

    mask = df["COMPDAT_curr"]

    if mask.sum() > 0:

        system = "METRIC"

        cols = ["CDIAM", "CTFAC", "CEKH", "CSKIN"]
        df_subset = df.loc[mask, cols].astype(np.float32)

        # Check if there is no missing data
        n_missing = df_subset.isnull().sum()
        n_missing = n_missing[n_missing > 0].to_dict()
        if len(n_missing) > 0:
            msg = f"Can not calculate CEFR due to missing data in the columns that are used in the calculation: {n_missing}"
            logger.error(msg)
            raise ValueError(msg)

        # df["CEFR"] = df["CEFR"].astype('object')

        # save_pkl(Path('df_subset.pkl'), df_subset)
        # save_pkl(Path('df.pkl'), df)

        df.loc[mask, "CEFR"] = (
            df_subset["CDIAM"]
            / 2
            * np.exp(
                2 * np.pi * βC[system] * df_subset["CEKH"] / df_subset["CTFAC"]
                - df_subset["CSKIN"]
            )
        )

    # Set COMPDAT_curr values to default
    df["COMPDAT_curr"] = False


def calculate_cdfac(df: pd.DataFrame) -> None:
    """
    Calculates CDFAC for each perforation in the dataframe
    where it is necessary.
    The dataframe is modified in-place.

    Args:
        df (pd.DataFrame):
            Dataframe with perforation data.
    """

    # Calculate masks to indicate a that WDFAC or CDFAC (from COMPDAT)
    # were specified at the current timestamp
    wdfac_change_mask = df["WDFAC_curr"].notnull().values
    cdfac_change_mask = df["CDFAC_curr"].notnull().values

    # Corresponding flags
    wdfac_changed = wdfac_change_mask.sum() > 0
    cdfac_changed = cdfac_change_mask.sum() > 0

    if not wdfac_changed and not cdfac_changed:
        pass
    else:

        # Identify perforations where CDFAC will be calculated
        mask = masks_union([wdfac_change_mask, cdfac_change_mask])

        # Identify corresponding wells
        wells = df.loc[mask].index.get_level_values("well_id").unique()

        # Corresponding mask (must include rows where 'mask == True')
        mask2 = df.index.get_level_values("well_id").isin(wells)

        # Determine a data subset where all calculations will be done
        cols = ["CTFAC", "CDFAC", "WDFAC_curr", "CDFAC_curr"]
        df_subset = df.loc[mask2, ["CSTAT"] + cols]
        df_subset[cols] = df_subset[cols].astype(np.float32)
        df_subset.reset_index(inplace=True)

        # Add masks data
        df_subset["WDFAC_change_mask"] = df_subset["WDFAC_curr"].notnull().values
        df_subset["CDFAC_change_mask"] = df_subset["CDFAC_curr"].notnull().values
        df_subset["change_mask"] = masks_union(
            [
                df_subset["WDFAC_change_mask"].values,
                df_subset["CDFAC_change_mask"].values,
            ]
        )

        # Calculate DFAC
        df_subset["DFAC"] = np.where(
            df_subset["WDFAC_change_mask"],
            df_subset["WDFAC_curr"],
            df_subset["CDFAC_curr"],
        )

        # Calculate ξ
        mask_opened = df_subset["CSTAT"] == "OPEN"
        df_subset["CTFAC_for_calc"] = df_subset["CTFAC"]
        df_subset.loc[~mask_opened, "CTFAC_for_calc"] = None
        df_subset["ξ"] = df_subset.groupby("well_id")["CTFAC_for_calc"].transform("sum")

        # Calculate δ
        df_subset["δ"] = np.where(
            df_subset["ξ"] == 0, 1, df_subset["ξ"] / df_subset["CTFAC_for_calc"]
        )

        # Calculate CDFAC
        df_subset["CDFAC"] = np.where(
            df_subset["change_mask"],
            df_subset["DFAC"] * df_subset["δ"],
            df_subset["CDFAC"],
        )

        # Apply changes to the initial dataframe
        df.loc[mask2, "CDFAC"] = df_subset["CDFAC"].values

    # Fill in missing data for CDFAC as 0
    # This helps when a perforation is new and neither CDFAC (in COMPDAT) or WDFAC are specified
    df["CDFAC"].fillna(0, inplace=True)

    # Set WDFAC_curr and CDFAC_curr values to default (None)
    df["WDFAC_curr"] = None
    df["CDFAC_curr"] = None
