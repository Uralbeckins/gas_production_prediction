"""
Context manager for handling parsed data
"""

from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ..data import ContextContent, ParsedContent
from ..data.context import NonScheduleContextContent
from ..data.simple import DatafileGroups
from ..errors import *
from ..logger import get_logger
from ..parsers import MainParser
from ..parsers.keyword_parsers import *
from ..parsers.keyword_parsers.operater import OPERATERS
from ..utils.common import TempClassAttribute, read_pkl
from ..utils.graph import merge_graphs
from ..utils.grid import (
    ArithmeticEvaluator,
    calculate_block_centroid,
    calculate_block_size,
    calculate_block_volume,
    calculate_xy,
    create_grid_to_map_converter,
)
from ..utils.parser import parse_coord, parse_zcorn
from ..utils.schedule import calculate_cdfac, calculate_cefr
from .constant import *

logger = get_logger("omega_parser.context_manager")


class ContextManager:
    """
    Context manager for parsed datafile via MainParser.

    The manager is able to:
    - initialize properly considering possible RESTART
      data in SOLUTION section and some data in SCHEDULE
      section before the first declared date.
    - update the current state of data stored in ContextContent
      via 'step' function
    - validate the data on each step (e.g. raise error in case
      of data inconsistencies)

    Attributes:
        sections (List[str]):
            List of all section names
        timestamp_format (str):
            Timestamp format
        content (ParsedContent):
            Parsed content of the datafile
        context (ContextContent):
            Object containing the current state of the data.
        verbose (int):
            Verbosity level
    """

    sections: List[str] = list(ParsedContent().model_dump().keys())
    timestamp_format: str = "%d %b %Y %H:%M:%S"

    def __init__(
        self,
        content: ParsedContent,
        context: Optional[ContextContent] = None,
        verbose: int = 1,
    ) -> None:
        """
        Initializes the context manager up to the first timestamp
        in SCHEDULE section.

        Args:
            content (ParsedContent):
                Parsed content of the datafile
            context (Optional[ContextContent], optional):
                Instance of ContextContent with possibly some data.
                Stored schedule data will be ignored.
                Defaults to None
            verbose (int):
                Verbosity level
        """
        self.verbose = verbose
        self.content = content
        self.context = context
        self._section = "__"
        self._keyword = "__"
        self._initialize()

    ###################################################################################
    # Auxiliary functions

    def _is_restart_timestamp(self) -> None:
        if self._has_restart:
            return self.context.schedule.timestamp <= self._last_restart_timestamp
        return False

    def initialize_timestamps(self) -> None:
        """
        Initializes timestamps.
        """
        timestamps = list(self.content.SCHEDULE.keys())
        if self._has_restart:
            timestamps.extend(list(self.content.SOLUTION["RESTART"].SCHEDULE.keys()))

        timestamps.sort()
        self.context.schedule.timestamp = None
        self.context.schedule.timestamps = timestamps
        self.context.schedule.n_iter = 0

    def initialize_with_default(self) -> None:
        """
        Sets default values in well_data and perforation_data tables
        for certain columns and keywords
        """

        # Well data
        self._adjust_dtypes(
            table=self.context.schedule.well_data,
            keywords=[
                "WELSPECS",
                "WCONPROD",
                "WDFAC",
                "WEFAC",
                "WECON",
                "WVFPDP",
                "WVFPEXP",
                "WTEST",
                "WORKTHP",
            ],
            special_keywords=["WELSPECS", "WCONPROD"],
            use_initial_dtypes=True,
            use_secondary_dtypes=False,
            add_default_value=True,
            skip_identifiers=True,
            skip_non_existing=False,
        )

        # Perforation data
        self._adjust_dtypes(
            table=self.context.schedule.perforation_data,
            keywords=[
                "COMPDAT",
                "COMPLUMP",
                "WPIMULT",
            ],
            special_keywords=[
                "COMPDAT",
                "COMPLUMP",
                "WPIMULT",
            ],
            use_initial_dtypes=True,
            use_secondary_dtypes=False,
            add_default_value=False,
            skip_identifiers=True,
            skip_non_existing=False,
        )

        for col, (v, d) in {
            "COMPDAT_curr": (False, bool),
            "WDFAC_curr": (None, np.float32),
            "CDFAC_curr": (None, np.float32),
            "CDFAC": (0.0, np.float32),
            "exists": (False, bool),
            "COMPLUMP": (
                self.context.schedule.perforation_data.index.get_level_values("K"),
                pd.UInt16Dtype(),
            ),
        }.items():
            self.context.schedule.perforation_data[col] = v
            self.context.schedule.perforation_data[col] = (
                self.context.schedule.perforation_data[col].astype(d)
            )

        # group data
        self._adjust_dtypes(
            table=self.context.schedule.group_data,
            keywords=[
                "NWATREM",
                "NODEPROP",
                "COMPOFF",
                "GCONSUMP",
                "GCONPROD",
                "GECON",
                "GEFAC",
            ],
            special_keywords=[],
            use_initial_dtypes=True,
            use_secondary_dtypes=False,
            add_default_value=[False, False, False, False, False, False, True],
            skip_identifiers=True,
            skip_non_existing=False,
        )

        # edge data
        self._adjust_dtypes(
            table=self.context.schedule.edge_data,
            keywords=["BRANPROP", "NETCOMPA"],
            special_keywords=[],
            use_initial_dtypes=True,
            use_secondary_dtypes=False,
            add_default_value=[True, False],
            skip_identifiers=True,
            skip_non_existing=False,
        )

    def _adjust_dtypes(
        self,
        table: pd.DataFrame,
        keywords: List[str],
        special_keywords: List[str] = [],
        use_initial_dtypes: bool = False,
        use_secondary_dtypes: bool = False,
        add_default_value: Union[bool, List[bool]] = False,
        skip_identifiers: bool = True,
        skip_non_existing: bool = True,
    ) -> None:

        def _is_identifier_col(col: str) -> bool:
            return ("undefined" in col) or (
                col
                in {
                    "well_id",
                    "I",
                    "J",
                    "K",
                    "K_end",
                    "COMPLUMP_start",
                    "COMPLUMP_end",
                    "child_id",
                    "parent_id",
                    "group_id",
                }
            )

        if isinstance(add_default_value, bool):
            add_default_values = [add_default_value for _ in range(len(keywords))]
        else:
            add_default_values = add_default_value.copy()

        for i, keyword in enumerate(keywords):
            parser = globals()[keyword + "Parser"]()

            if add_default_values[i]:
                if hasattr(parser, "_default_values"):
                    for col, value in parser._default_values.items():
                        if skip_identifiers and _is_identifier_col(col):
                            continue
                        if skip_non_existing and (col not in table):
                            continue
                        if keyword in special_keywords:
                            value = None
                        table[col] = value
                if hasattr(parser, "_default_value"):
                    table[keyword] = parser._default_value

            if hasattr(parser, "_dtype") and use_initial_dtypes:
                if keyword not in table:
                    table[keyword] = None
                try:
                    table[keyword] = table[keyword].astype(parser._dtype)
                except:
                    pass

            for attr, use_flag in (
                ("_dtypes", use_initial_dtypes),
                ("_dtypes2", use_secondary_dtypes),
            ):
                if not use_flag:
                    continue
                for col, dtype in getattr(parser, attr, {}).items():
                    if skip_identifiers and _is_identifier_col(col):
                        continue
                    if skip_non_existing and (col not in table):
                        continue
                    if col not in table:
                        table[col] = None
                    try:
                        table[col] = table[col].astype(dtype)
                    except:
                        continue

    def _get_timestamp_data(self) -> Dict[str, Any]:
        """
        Returns the data given the timestamp specified in ContextContent.

        Returns:
            Dict[str, Any]:
                Timestamp data, where key=keyword
        """

        if self._is_restart_timestamp():
            if self.verbose > 1:
                logger.info(
                    f"[RESTART] Iteration: {self.context.schedule.n_iter}; timestamp: '{self.context.schedule.timestamp}'"
                )
            return self.content.SOLUTION["RESTART"].SCHEDULE[
                self.context.schedule.timestamp
            ]
        else:
            if self.verbose > 1:
                logger.info(
                    f"[SCHEDULE] Iteration: {self.context.schedule.n_iter}; timestamp: '{self.context.schedule.timestamp}'"
                )
            return self.content.SCHEDULE[self.context.schedule.timestamp]

    def _prefix(self) -> str:
        """
        Returns prefix to add when logging

        Returns:
            str:
                Prefix
        """
        if isinstance(self.context.schedule.timestamp, datetime) or isinstance(
            self.context.schedule.timestamp, str
        ):
            ts = f"{self.context.schedule.timestamp} — "
        else:
            ts = f""

        return f"{self._section}.{self._keyword} — {ts}"

    def error_catcher(func: Callable) -> Callable:
        """
        Decorator to catch errors where needed
        """

        def wrapper(self, *args, **kwargs):
            try:
                result = func(self, *args, **kwargs)
            except Exception as e:
                msg = (
                    self._prefix() + f"There was an error while calling {func.__name__}"
                )
                logger.error(msg)
                raise Exception(msg) from e
            return result

        return wrapper

    @staticmethod
    def expand_intervals(df: pd.DataFrame) -> pd.DataFrame:
        """
        Reforms COMPDAT dataframe so that each row specifies
        a separate cube.

        Args:
            df (pd.DataFrame):
                Dataframe with COMPDAT data

        Returns:
            pd.DataFrame:
                Reformed dataframe
        """
        # Create interval ID within each well group
        df = df.copy()
        df["Id"] = df.groupby("well_id").cumcount()

        # Calculate interval length (number of coordinates)
        length = (df["K_end"] - df["K"] + 1).clip(lower=0).astype(pd.Int16Dtype())

        # Expand rows while preserving all columns
        expanded = df.loc[df.index.repeat(length)].reset_index(drop=True)

        # Generate coordinates within each interval
        expanded["K"] = expanded["K"] + expanded.groupby(df.index).cumcount()

        # Move coord and id columns to front for clarity
        col_order = ["well_id", "Id", "I", "J", "K"] + [
            c for c in expanded if c not in {"well_id", "Id", "I", "J", "K"}
        ]
        col_order.remove("K_end")
        return expanded[col_order]

    def _accumulate_perf_mask(self, mask: pd.Series, row: pd.Series) -> pd.Series:
        """
        Accumulates mask for perforation table based on given row values and base mask

        Args:
            mask (pd.Series):
                Base mask
            row (pd.Series):
                Row with perforation-related fields

        Returns:
            pd.Series:
                Accumulated mask
        """

        for col in ["I", "J"]:
            if (col in row) and (not pd.isna(row[col])):
                mask &= self.context.schedule.perforation_data.index.get_level_values(
                    col
                ) == int(row[col])

        col = "COMPLUMP_start"
        if (col in row) and (not pd.isna(row[col])):
            mask &= self.context.schedule.perforation_data["COMPLUMP"] >= int(row[col])

        col = "COMPLUMP_end"
        if (col in row) and (not pd.isna(row[col])):
            mask &= self.context.schedule.perforation_data["COMPLUMP"] <= int(row[col])

        if "K_end" in row:
            if not pd.isna(row["K_end"]):
                mask &= self.context.schedule.perforation_data.index.get_level_values(
                    "K"
                ) <= int(row["K_end"])

            if ("K" in row) and (not pd.isna(row["K"])):
                mask &= self.context.schedule.perforation_data.index.get_level_values(
                    "K"
                ) >= int(row["K"])
        elif ("K" in row) and (not pd.isna(row["K"])):
            mask &= self.context.schedule.perforation_data.index.get_level_values(
                "K"
            ) == int(row["K"])

        return mask

    ###################################################################################
    # Initialization functions

    def _initialize(self) -> None:
        """
        Initializes the context manager.
        """
        self._has_restart = ("RESTART" in self.content.SOLUTION) and isinstance(
            self.content.SOLUTION["RESTART"], ParsedContent
        )
        if isinstance(self.context, ContextContent):
            if self.verbose > 1:
                logger.info(
                    "Skipping an initalization of the non-schedule data since "
                    "ContextContent was passed to ContextManager during initalization"
                )
            # Clean schedule data
            self.context.schedule.clean_schedule_data()
        else:
            self.context = ContextContent()
            self._init_persistent_data()

    def _init_persistent_data(self) -> None:
        """
        Initializes ContextContent with persistent data
        (data from sections excluding SCHEDULE and SOLUTION.RESTART)
        """

        def _init(is_history: bool):
            attr = "history" if is_history else "forecast"
            if self.verbose > 0:
                logger.info(
                    f"----------> INITIALIZATION of persistent data (non-schedule data) for {attr}"
                )
            if is_history:
                sorted_data = sorted(
                    self.content.SOLUTION["RESTART"].keywords_order,
                    key=lambda x: SECTIONS_PROCESSING_ORDER.index(x[0]),
                )
            else:
                sorted_data = sorted(
                    self.content.keywords_order,
                    key=lambda x: SECTIONS_PROCESSING_ORDER.index(x[0]),
                )
            iterator = tqdm(sorted_data, desc="Initializing non-schedule data")
            iterator.set_postfix({"section": None, "keyword": None, "pos": None})
            for section, keyword, pos in iterator:
                iterator.set_postfix(
                    {"section": section, "keyword": keyword, "pos": pos - 1}
                )
                with TempClassAttribute(self, "_section", section):
                    with TempClassAttribute(self, "_keyword", keyword):
                        self._update_persistent_keyword_data(
                            context=getattr(self.context, attr),
                            content=(
                                self.content.SOLUTION["RESTART"]
                                if is_history
                                else self.content
                            ),
                            pos=pos - 1,
                        )
            self._update_persistent_keyword_data_final(
                context=getattr(self.context, attr)
            )
            if self.verbose > 0:
                logger.info(
                    f"<---------- INITIALIZATION of persistent data has been completed for {attr}"
                )

        if self._has_restart:
            _init(is_history=True)
        _init(is_history=False)

    def init_schedule_data(self) -> None:
        """
        Initializes ContextContent with RESTART and SCHEDULE data.
        In case of SCHEDULE section, data before the first timestamp is used
        for initialization.
        """

        if self.verbose > 0:
            logger.info("----------> INITIALIZATION of schedule data")

        self._has_restart = (
            ("RESTART" in self.content.SOLUTION)
            and isinstance(self.content.SOLUTION["RESTART"], ParsedContent)
            and (len(self.content.SOLUTION["RESTART"].SCHEDULE) > 0)
        )

        if self._has_restart:
            self._last_restart_timestamp = max(
                self.content.SOLUTION["RESTART"].SCHEDULE.keys()
            )
        self._first_forecast_timestamp = min(self.content.SCHEDULE.keys())

        # Collecting unique objects data
        self.initialize_timestamps()
        for _ in self.context.schedule.timestamps:
            self.collect()

        ### Prepare ground network related data
        self.prepare_network_data()

        ### Reinitialize timestamps
        self.initialize_timestamps()

        ### Initialize columns with default values
        self.initialize_with_default()

        # ### Add history grid specs data for now (in case of existing history)
        if self._has_restart:
            self._add_grid_specs_to_perf_data(history=True)

        if self.verbose > 0:
            logger.info(
                "<---------- INITIALIZATION of schedule data has been completed"
            )

    @error_catcher
    def _update_persistent_keyword_data_final(
        self,
        context: NonScheduleContextContent,
    ) -> None:
        """
        Applies final updates to the ContextContent using non-schedule data

        Args:
            context (NonScheduleContextContent):
                Class isntance that holds non-schedule data
        """

        def _add_ofp_data_from_tables(
            context: NonScheduleContextContent,
            region_id: int,
            col_to_value: Dict[str, float],
        ) -> None:
            if len(col_to_value) > 0:
                mask = (context.GRID["SATNUM"] == region_id).values.astype(np.uint8)
                for col, fill_value in col_to_value.items():
                    values = context.GRID[col].values
                    na_mask = np.where(
                        mask + np.isnan(values).astype(np.uint8) == 2, True, False
                    )
                    values = np.where(na_mask, fill_value, values)
                    context.GRID[col] = values.astype(np.float32)

        #########################################################
        ### Add VOLUME, X, Y, Z, DX, DY, DZ data to grid_specs dataframe

        if all(v in context.GRID for v in ["x000", "z1"]):
            if self.verbose > 1:
                logger.info(
                    "Calculating block's VOLUME, DX, DY, DZ and X, Y, Z coordinatates..."
                )

            context.GRID = calculate_xy(df=context.GRID)
            context.GRID["VOLUME"] = calculate_block_volume(df=context.GRID)
            context.GRID[["X", "Y", "Z"]] = calculate_block_centroid(df=context.GRID)
            context.GRID[["DX", "DY", "DZ"]] = calculate_block_size(df=context.GRID)
            if "MAPAXES" in context.RUNSPEC:
                grid_to_map = create_grid_to_map_converter(**context.RUNSPEC["MAPAXES"])
                context.GRID[["X_init", "Y_init"]] = grid_to_map(
                    s=context.GRID["X"],
                    t=context.GRID["Y"],
                )
            if self.verbose > 1:
                logger.info("Done")

        #########################################################
        ### Add saturation-related data to grid_specs dataframe
        ### where there are None values

        has_gas_data = context.PROPS["SGFN"] is not None
        has_water_data = context.PROPS["SWFN"] is not None

        if has_water_data:
            if self.verbose > 1:
                logger.info(
                    "Calculating water saturation points from saturation_water_function..."
                )
            swl = context.PROPS["SWFN"].groupby("SATNUM")["SW"].first().to_dict()
            swcr = (
                context.PROPS["SWFN"]
                .query("KRW == 0")
                .groupby("SATNUM")["SW"]
                .last()
                .to_dict()
            )
            swu = context.PROPS["SWFN"].groupby("SATNUM")["SW"].last().to_dict()
            krw = context.PROPS["SWFN"].groupby("SATNUM")["KRW"].last().to_dict()
            if self.verbose > 1:
                logger.info("Done")

        if has_gas_data:
            if self.verbose > 1:
                logger.info(
                    "Calculating gas saturation points from saturation_gas_function..."
                )
            sgl = context.PROPS["SGFN"].groupby("SATNUM")["SG"].first().to_dict()
            sgcr = (
                context.PROPS["SGFN"]
                .query("KRG == 0")
                .groupby("SATNUM")["SG"]
                .last()
                .to_dict()
            )
            sgu = context.PROPS["SGFN"].groupby("SATNUM")["SG"].last().to_dict()
            krg = context.PROPS["SGFN"].groupby("SATNUM")["KRG"].last().to_dict()
            if self.verbose > 1:
                logger.info("Done")

        if self.verbose > 1:
            logger.info(
                "Filling in missing data for saturation points using data from saturation functions..."
            )
        for region_id in context.GRID["SATNUM"].unique():
            if region_id > 0:
                col_to_value = {}
                if has_gas_data:
                    col_to_value["SGL"] = sgl[region_id]
                    col_to_value["SGCR"] = sgcr[region_id]
                    col_to_value["SGU"] = sgu[region_id]
                    col_to_value["KRG"] = krg[region_id]
                if has_water_data:
                    col_to_value["SWL"] = swl[region_id]
                    col_to_value["SWCR"] = swcr[region_id]
                    col_to_value["SWU"] = swu[region_id]
                    col_to_value["KRW"] = krw[region_id]
                if has_gas_data and has_water_data:
                    sgfn = context.PROPS["SGFN"].query(f"SATNUM == {region_id}")
                    swfn = context.PROPS["SWFN"].query(f"SATNUM == {region_id}")
                    col_to_value["KRGR"] = np.interp(
                        x=1 - sgcr[region_id], xp=swfn["SW"], fp=swfn["KRW"]
                    )
                    col_to_value["KRWR"] = np.interp(
                        x=1 - swcr[region_id], xp=sgfn["SG"], fp=sgfn["KRG"]
                    )
                _add_ofp_data_from_tables(context, region_id, col_to_value)
        if self.verbose > 1:
            logger.info("Done")

    @error_catcher
    def _update_persistent_keyword_data(
        self, context: NonScheduleContextContent, content: ParsedContent, pos: int
    ) -> None:
        """
        Updates ContextContent with data from the non-schedule sections

        Args:
            context (NonScheduleContextContent):
                Non-schedule data
            content (ParsedContent):
                Object with parsed model data
            pos (int):
                Position of the current keyword in the content
                (i.e. if the same keyword is specified multiple times in the same
                section)
        """

        #########################################################
        ### Keyword to create a grid_specs dataframe

        if self._keyword == "DIMENS":
            vals = getattr(content, self._section)[self._keyword][pos]
            getattr(context, self._section)[self._keyword] = (
                vals["NX"],
                vals["NY"],
                vals["NZ"],
            )

            # grid_specs
            k, j, i = np.mgrid[
                1 : context.RUNSPEC["DIMENS"][2] + 1,
                1 : context.RUNSPEC["DIMENS"][1] + 1,
                1 : context.RUNSPEC["DIMENS"][0] + 1,
            ].astype(np.uint16)
            context.GRID = pd.DataFrame(
                {"K": k.ravel(), "J": j.ravel(), "I": i.ravel()}
            )

            context.GRID.set_index(["I", "J", "K"], inplace=True)

            context.GRID[KEYWORDS_FOR_GRID_SPECS_DF] = np.nan

        #########################################################
        ### Keywords that are simply added to grid_specs dataframe

        # grid specs columns
        if (self._keyword in KEYWORDS_FOR_GRID_SPECS_DF) or self._keyword.startswith(
            "ARR"
        ):
            context.GRID[self._keyword] = getattr(content, self._section)[
                self._keyword
            ][pos]["values"]

        #########################################################
        ### Keywords that are simply added to context as a table

        # context tables
        if self._keyword in SIMPLE_NON_SCHEDULE_KEYWORDS_TO_ADD:
            getattr(context, self._section)[self._keyword] = getattr(
                content, self._section
            )[self._keyword][pos]

        #########################################################
        ### Keywords that add coordinates data to grid_specs dataframe

        if self._keyword == "MAPAXES":
            vals = getattr(content, self._section)[self._keyword][pos]["values"]
            getattr(context, self._section)[self._keyword] = {
                "x1": vals[0],
                "y1": vals[1],
                "x0": vals[2],
                "y0": vals[3],
                "x2": vals[4],
                "y2": vals[5],
            }

        if self._keyword == "ZCORN":

            context.GRID[[f"z{i}" for i in range(1, 9)]] = parse_zcorn(
                data=content.GRID["ZCORN"][pos]["values"],
                NX=context.RUNSPEC["DIMENS"][0],
                NY=context.RUNSPEC["DIMENS"][1],
                NZ=context.RUNSPEC["DIMENS"][2],
            )

        if self._keyword == "COORD":
            tmp = parse_coord(
                data=content.GRID["COORD"][pos]["values"],
                NX=context.RUNSPEC["DIMENS"][0],
                NY=context.RUNSPEC["DIMENS"][1],
                NZ=context.RUNSPEC["DIMENS"][2],
            )

            context.GRID.reset_index(inplace=True)
            context.GRID = context.GRID.merge(
                tmp,
                on=["I", "J"],
                how="left",
            )
            context.GRID.set_index(["I", "J", "K"], inplace=True)

        #########################################################
        ### Keywords that modify columns in the grid_specs dataframe

        # COPY
        if self._keyword == "COPY":
            for k, v in getattr(content, self._section)[self._keyword][pos].items():
                if v not in context.GRID.columns:
                    msg = f"Unable to copy data from {v} to {k} since {v} is not found in grid_specs"
                    logger.error(msg)
                    raise KeyError(msg)
                context.GRID[k] = context.GRID[v].values

        # OPERATER
        if self._keyword == "OPERATER":
            if "OPERNUM" in context.GRID:
                for (kw, region_id), config in getattr(content, self._section)[
                    self._keyword
                ][pos].items():
                    mask = context.GRID["OPERNUM"] == region_id
                    for subconfig in config:
                        func = OPERATERS[subconfig[0]](a=subconfig[2], b=subconfig[3])
                        if subconfig[1] in context.GRID.columns:
                            if kw not in context.GRID.columns:
                                context.GRID[kw] = np.nan
                            context.GRID.loc[mask, kw] = func(
                                X=context.GRID.loc[mask, subconfig[1]].values,
                                R=context.GRID.loc[mask, kw].values,
                            )
                        else:
                            logger.warning(
                                f"Unable to apply OPERATOR ({(kw, region_id), subconfig}):  "
                                f"Argument {subconfig[1]} was not found in the grid_specs data"
                            )

        # ARITHMETIC
        if self._keyword == "ARITHMETIC":
            evaluator = ArithmeticEvaluator()
            for expression in getattr(content, self._section)[self._keyword][pos]:
                evaluator.eval(df=context.GRID, expression=expression)

        # MINVALUE & MAXVALUE
        if self._keyword in ["MINVALUE", "MAXVALUE"]:

            # Precompute frequently accessed values
            section_data = getattr(content, self._section)
            keyword_data = section_data[self._keyword][pos]

            for kw, data in keyword_data.items():
                if kw not in context.GRID:
                    msg = self._prefix() + (
                        f"Can not apply {self._keyword} for {kw}"
                        f"since it is not found in grid_specs data."
                    )
                    logger.warning(msg)
                    continue

                # Extract clip value and prepare mask conditions
                clip_value = data["value"]
                mask_conditions = []

                # Process conditions
                for key in list(data.keys())[1:]:
                    if not data[key]:
                        continue

                    level_char = key[-1]
                    level_values = context.GRID.index.get_level_values(
                        level_char
                    ).values

                    if "min" in key and data[key] > min(level_values):
                        mask_conditions.append(
                            np.where(level_values <= data[key], 1, 0)
                        )
                    elif "max" in key and data[key] < max(level_values):
                        mask_conditions.append(
                            np.where(level_values >= data[key], 1, 0)
                        )

                # Combine all mask conditions
                if mask_conditions:
                    n = len(mask_conditions)
                    mask_conditions = np.vstack(mask_conditions).sum(axis=0)
                    mask = np.where(mask_conditions == n, True, False)
                    del mask_conditions
                else:
                    mask = None

                # Set clip range based on keyword
                if self._keyword == "MINVALUE":
                    clip_range = [clip_value, None]
                else:
                    clip_range = [None, clip_value]

                # Apply the clipping operation
                if mask is not None:
                    context.GRID.loc[mask, kw] = context.GRID.loc[mask, kw].clip(
                        *clip_range
                    )
                else:
                    context.GRID[kw] = context.GRID[kw].clip(*clip_range)

                # Fill in remaining missing data with a clip value
                if context.GRID[kw].notnull().sum() > 0:
                    context.GRID[kw] = context.GRID[kw].fillna(data["value"])

    ###################################################################################
    # Collection functions (used during initialization)

    def collect(self) -> None:
        """
        Collects data for a given timestamp that identifies a unique
        essence for some tables in ContextContent (e.g. well_id for well data).
        The data is 'appended' to existing one.
        """

        if self.context.schedule.n_iter > len(self.context.schedule.timestamps):
            logger.error(
                f"Reached maximum possible iterations: {len(self.context.schedule.timestamps)}"
            )
        else:
            self.context.schedule.n_iter += 1
            self.context.schedule.timestamp = self.context.schedule.timestamps[
                self.context.schedule.n_iter - 1
            ]
            try:
                section = (
                    "SOLUTION.RESTART.SCHEDULE"
                    if self._is_restart_timestamp()
                    else "SCHEDULE"
                )
                with TempClassAttribute(self, "_section", section):
                    timestamp_data = self._get_timestamp_data()
                    self._collect_edges(timestamp_data)
                    self._collect_groups(timestamp_data)
                    self._collect_wells(timestamp_data)
                    self._collect_perforations(timestamp_data)

            except Exception as e:
                logger.info("An error occurred while doing collection")
                raise e

    @error_catcher
    def _collect_edges(self, timestamp_data: Dict[str, Any]) -> None:
        """Collects edges for the edges_data in ContextContent."""
        gruptree_edges = branprop_edges = welspecs_edges = None

        with TempClassAttribute(self, "_keyword", "WELSPECS"):
            if self._keyword in timestamp_data:
                welspecs_edges = sorted(
                    timestamp_data[self._keyword]
                    .reset_index()[["well_parent", "well_id"]]
                    .dropna(axis=0)
                    .drop_duplicates()
                    .values.tolist()
                )

        with TempClassAttribute(self, "_keyword", "GRUPTREE"):
            if self._keyword in timestamp_data:
                gruptree_edges = sorted(
                    timestamp_data[self._keyword]
                    .reset_index()[["parent_id", "child_id"]]
                    .dropna(axis=0)
                    .drop_duplicates()
                    .values.tolist()
                )

        with TempClassAttribute(self, "_keyword", "BRANPROP"):
            if self._keyword in timestamp_data:
                branprop_edges = sorted(
                    timestamp_data[self._keyword]
                    .reset_index()[["parent_id", "child_id"]]
                    .dropna(axis=0)
                    .drop_duplicates()
                    .values.tolist()
                )

        if gruptree_edges is not None:
            if self._is_restart_timestamp():
                self.context.schedule.history_graph["GRUPTREE"].add_edges_from(
                    gruptree_edges
                )
            else:
                self.context.schedule.forecast_graph["GRUPTREE"].add_edges_from(
                    gruptree_edges
                )

        if welspecs_edges is not None:
            if self._is_restart_timestamp():
                self.context.schedule.history_graph["BRANPROP"].add_edges_from(
                    welspecs_edges
                )
            else:
                self.context.schedule.forecast_graph["BRANPROP"].add_edges_from(
                    welspecs_edges
                )

        if branprop_edges is not None:
            if self._is_restart_timestamp():
                self.context.schedule.history_graph["BRANPROP"].add_edges_from(
                    branprop_edges
                )
            else:
                self.context.schedule.forecast_graph["BRANPROP"].add_edges_from(
                    branprop_edges
                )

    @error_catcher
    def _collect_groups(self, timestamp_data: Dict[str, Any]) -> None:
        """Collects nodes for the group_data in ContextContent."""

        groups = []

        with TempClassAttribute(self, "_keyword", "WELSPECS"):
            if self._keyword in timestamp_data:
                groups.extend(
                    sorted(
                        set(
                            timestamp_data[self._keyword]["well_parent"]
                            .dropna()
                            .unique()
                        )
                    )
                )

        with TempClassAttribute(self, "_keyword", "NODEPROP"):
            if self._keyword in timestamp_data:
                groups.extend(
                    sorted(set(timestamp_data[self._keyword].index.dropna().unique()))
                )

        with TempClassAttribute(self, "_keyword", "GRUPTREE"):
            if self._keyword in timestamp_data:
                groups.extend(
                    sorted(
                        set(
                            timestamp_data[self._keyword]
                            .reset_index()["child_id"]
                            .dropna()
                            .tolist()
                            + timestamp_data[self._keyword]
                            .reset_index()["parent_id"]
                            .dropna()
                            .tolist()
                        )
                    )
                )

        with TempClassAttribute(self, "_keyword", "BRANPROP"):
            if self._keyword in timestamp_data:
                groups.extend(
                    sorted(
                        set(
                            timestamp_data[self._keyword]
                            .reset_index()["child_id"]
                            .dropna()
                            .tolist()
                            + timestamp_data[self._keyword]
                            .reset_index()["parent_id"]
                            .dropna()
                            .tolist()
                        )
                    )
                )

        if groups:
            groups = sorted(set(groups))
            df = pd.DataFrame(index=pd.Index(groups, name="group_id"))
            if self.context.schedule.group_data is None:
                self.context.schedule.group_data = df
            else:
                self.context.schedule.group_data = (
                    self.context.schedule.group_data.merge(
                        df, left_index=True, right_index=True, how="outer"
                    )
                )

    @error_catcher
    def _collect_wells(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Collects well_ids for the well_data in ContextContent.
        The data only from WELSPECS keyword is used.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data

        Raises:
            ContextError:
                If any old well_ids found in new data.
        """

        old_wells = (
            set()
            if self.context.schedule.well_data is None
            else set(self.context.schedule.well_data.index)
        )

        with TempClassAttribute(self, "_keyword", "WELSPECS"):
            if self._keyword in timestamp_data:
                data = timestamp_data["WELSPECS"].copy()
                data[data.columns] = None
                data["exists"] = False
                data["n_opened"] = 0
                data["n_opened"] = data["n_opened"].astype(pd.UInt8Dtype())
                data["WSTAT"] = "SHUT"
                new_wells = set(data.index)
                intersection = old_wells & new_wells
                n_wells = len(intersection)
                if n_wells > 0:
                    msg = self._prefix() + (
                        f"Found {n_wells} wells that were already specified in well_data"
                    )
                    logger.error(msg)
                    raise ContextError(msg)

                # add new data
                self.context.schedule.well_data = pd.concat(
                    [self.context.schedule.well_data, data],
                    axis=0,
                )

    @error_catcher
    def _collect_perforations(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Collects perforation coords for the perforation_data in ContextContent.
        The data only from COMPDAT keyword is used.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data

        Raises:
            ContextError:
                If any old perforations found in new data.
        """

        with TempClassAttribute(self, "_keyword", "COMPDAT"):

            if "COMPDAT" in timestamp_data:

                data = timestamp_data["COMPDAT"].reset_index(names="well_id")

                # Check if well ids exist in well_data
                well_ids = data["well_id"].drop_duplicates()
                mask = ~well_ids.isin(self.context.schedule.well_data.index)
                if sum(mask) > 0:
                    msg = (
                        self._prefix()
                        + f"Found {sum(mask)} wells that are not in well data"
                    )
                    logger.error(msg)
                    raise ContextError(msg)

                data["K"] = data["K"].astype(pd.UInt16Dtype())

                # Fill in missing data for K_end
                mask = data["K_end"].isnull()
                data.loc[mask, "K_end"] = (
                    data.groupby("well_id")["K"].shift(-1).sub(1).fillna(data["K"])
                )

                data["K_end"] = data["K_end"].astype(pd.UInt16Dtype())

                # Fill in missing data for I and J using data from well_data
                mask_I = data["I"].isnull()
                mask_J = data["J"].isnull()
                if sum(mask_I) + sum(mask_J) > 0:
                    data = data.merge(
                        self.context.schedule.well_data[["well_I", "well_J"]],
                        left_on="well_id",
                        right_on=self.context.schedule.index,
                        how="left",
                    )
                    data.loc[mask_I, "I"] = data.loc[mask_I, "well_I"]
                    data.loc[mask_J, "J"] = data.loc[mask_J, "well_J"]
                    data.drop(columns=["well_I", "well_J"], inplace=True)

                # Adjust data types
                data["I"] = data["I"].astype(pd.UInt16Dtype())
                data["J"] = data["J"].astype(pd.UInt16Dtype())

                # Reform the dataframe
                data = self.expand_intervals(data)

                # Set the desired index
                data.set_index(["well_id", "I", "J", "K"], inplace=True)

                # Update the dataframe in the timestamp data
                timestamp_data["COMPDAT"] = data.copy(deep=True)

                # Add new perforations data
                data.drop(columns=data.columns, inplace=True)
                if self.context.schedule.perforation_data is None:
                    self.context.schedule.perforation_data = data
                else:
                    mask = ~data.index.isin(
                        self.context.schedule.perforation_data.index
                    )
                    self.context.schedule.perforation_data = pd.concat(
                        [self.context.schedule.perforation_data, data.loc[mask]],
                        axis=0,
                    )

    def prepare_network_data(self) -> None:
        """Prepares ground network data after `collection` process"""

        # Create merged graph for forecast data
        self.context.schedule.forecast_graph["merged"] = (
            self.context.schedule.forecast_graph["BRANPROP"].copy()
        )
        for attr, k in [
            ("forecast_graph", "GRUPTREE"),
            ("history_graph", "GRUPTREE"),
            ("history_graph", "BRANPROP"),
        ]:
            merge_graphs(
                G=self.context.schedule.forecast_graph["merged"],
                G2=getattr(self.context.schedule, attr)[k],
            )

        # Form edges dataframe
        edges = list(self.context.schedule.forecast_graph["merged"].edges)
        self.context.schedule.edge_data = pd.DataFrame(
            index=pd.MultiIndex.from_arrays(
                np.array(edges).T[::-1, :], names=("child_id", "parent_id")
            )
        )

    ###################################################################################
    # Step functions (used during initialization and when performing steps)

    def step(self) -> None:
        """
        Performs a single step, which updates the current state of
        the ContextContent with the data from a new timestamp
        """
        if self.context.schedule.n_iter >= len(self.context.schedule.timestamps):
            msg = f"Reached maximum possible iterations: {len(self.context.schedule.timestamps)}"
            logger.warning(msg)
        else:
            self.context.schedule.n_iter += 1
            self.context.schedule.timestamp = self.context.schedule.timestamps[
                self.context.schedule.n_iter - 1
            ]

            # Check if the new timestamp is the first forecast timestamp
            if self.context.schedule.timestamp == self._first_forecast_timestamp:

                # Update grid specs data with the data for forecast model
                self._add_grid_specs_to_perf_data(history=False)

            try:
                section = (
                    "SOLUTION.RESTART.SCHEDULE"
                    if self._is_restart_timestamp()
                    else "SCHEDULE"
                )
                with TempClassAttribute(self, "_section", section):
                    self._step()
            except Exception as e:
                logger.info("An error occurred while performing a step. ")
                raise e

    def _step(self) -> None:
        """
        See 'step' function.
        """
        timestamp_data = self._get_timestamp_data()

        # Get keywords that are specified for the current timestamp
        keywords = list(timestamp_data.keys())

        # Sort keywords in the order of processing
        keywords.sort(
            key=lambda kw: (
                SCHEDULE_KEYWORDS_PROCESSING_ORDER.index(kw)
                if kw in SCHEDULE_KEYWORDS_PROCESSING_ORDER
                else 1e9
            )
        )

        # Process each keyword
        for kw in keywords:

            with TempClassAttribute(self, "_keyword", kw):

                self._update_udq(timestamp_data)
                self._update_vfp(timestamp_data)
                self._update_edge_data(timestamp_data)
                self._update_group_data(timestamp_data)
                self._update_well_data(timestamp_data)
                self._update_perforation_data(timestamp_data)

        # Perform final updates
        self._update_final()

    ###################################################################################
    # Update functions (used during initialization and when performing steps)

    @error_catcher
    def _add_grid_specs_to_perf_data(self, history: bool = False) -> None:
        """
        Adds relevant grid specs data to perforation data.

        Args:
            history (bool):
                Whether to add data from the history.
        """

        self.context.schedule.perforation_data.reset_index(inplace=True)
        self.context.schedule.perforation_data.set_index(["I", "J", "K"], inplace=True)
        attr = "history" if history else "forecast"
        for col in COLUMNS_TO_ADD:
            values = getattr(self.context, attr).GRID.loc[
                self.context.schedule.perforation_data.index, col
            ]
            self.context.schedule.perforation_data[col] = values.values
            self.context.schedule.perforation_data[col] = (
                self.context.schedule.perforation_data[col].astype(values.dtype)
            )
        self.context.schedule.perforation_data.reset_index(inplace=True)
        self.context.schedule.perforation_data.set_index(
            ["well_id", "I", "J", "K"], inplace=True
        )

    @error_catcher
    def _update_final(self) -> None:
        """
        Performs final updates at the current timestamp
        """

        ### Update CDFAC
        calculate_cdfac(
            df=self.context.schedule.perforation_data,
        )

        ### Update CEFR
        calculate_cefr(
            df=self.context.schedule.perforation_data,
        )

        self.context.schedule.udq_data.update(self.context.schedule.timestamp)
        self.context.schedule.vfp_data.update(
            self.context.schedule.timestamp,
        )

    @error_catcher
    def _update_udq(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Updates udq data in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        if self._keyword == "UDQ":
            self.context.schedule.udq_data.update(
                self.context.schedule.timestamp,
                timestamp_data["UDQ"],
            )

    @error_catcher
    def _update_vfp(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Updates vfp tables in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        if self._keyword == "VFPPROD":
            self.context.schedule.vfp_data.update(
                self.context.schedule.timestamp,
                timestamp_data["VFPPROD"],
            )

    @error_catcher
    def _update_edge_data(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Updates edge data in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        for kw in [
            "BRANPROP",
            "NETCOMPA",
        ]:
            if (self._keyword == kw) and (kw in timestamp_data):
                mask = ~(timestamp_data[self._keyword].index.duplicated(keep="last"))
                self.context.schedule.edge_data.loc[
                    timestamp_data[self._keyword].loc[mask].index,
                    timestamp_data[self._keyword].columns,
                ] = (
                    timestamp_data[self._keyword].loc[mask].values
                )

    @error_catcher
    def _update_group_data(self, timestamp_data: Dict[str, Any]) -> None:
        """
        Updates group data in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        for kw in [
            "NWATREM",
            "NODEPROP",
            "COMPOFF",
            "GCONSUMP",
            "GCONPROD",
            "GECON",
            "GEFAC",
        ]:
            if (self._keyword == kw) and (kw in timestamp_data):

                data = timestamp_data[self._keyword].copy()
                columns = data.columns

                # Create processing groups: batch consecutive
                # non-wildcard rows, process wildcards individually
                processing_groups = self._create_processing_groups2(data)

                # Pre-validate all specific wells in one batch
                self._pre_validate_specific_groups(processing_groups)

                # Process groups in order
                for group_type, group_data in processing_groups:

                    self._process_groups_group(
                        data=group_data,
                        columns=columns,
                        is_pattern=group_type == "pattern",
                    )

    @error_catcher
    def _update_well_data(self, timestamp_data: Dict[str, Any]):
        """
        Updates well data in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        if (self._keyword == "WELSPECS") and ("WELSPECS" in timestamp_data):
            self.context.schedule.well_data.loc[
                timestamp_data[self._keyword].index, "exists"
            ] = True
            self.context.schedule.well_data.loc[
                timestamp_data[self._keyword].index,
                timestamp_data[self._keyword].columns,
            ] = timestamp_data[self._keyword].values

        for keyword in [
            "WEFAC",
            "WECON",
            "WDFAC",
            "WVFPDP",
            "WCONPROD",
            "WCONHIST",
            "WELOPEN",
            "WVFPEXP",
            "WTEST",
            "WORKTHP",
        ]:
            if (self._keyword == keyword) and (keyword in timestamp_data):

                data = timestamp_data[self._keyword].copy()
                columns = data.columns

                # Create processing groups: batch consecutive
                # non-wildcard rows, process wildcards individually
                processing_groups = self._create_processing_groups(data)

                # Pre-validate all specific wells in one batch
                self._pre_validate_specific_wells(processing_groups)

                # Process groups in order
                for group_type, group_data in processing_groups:

                    self._process_wells_group(
                        data=group_data,
                        columns=columns,
                        is_wildcard=group_type == "wildcard",
                    )

    @error_catcher
    def _update_perforation_data(self, timestamp_data: Dict[str, Any]):
        """
        Updates perforation data in ContextContent with the data
        from a new timestamp.

        Args:
            timestamp_data (Dict[str, Any]):
                Timestamp data
        """

        if (self._keyword == "COMPDAT") and ("COMPDAT" in timestamp_data):

            # Get timestamp data
            tmp_data = timestamp_data[self._keyword]
            tmp_data["COMPDAT_curr"] = True

            # Omit SATNUM (TODO: this is a temporate solution)
            tmp_data.drop(columns=["SATNUM"], inplace=True)

            # Rename CDFAC to CDFAC_curr
            # (since it is used to calculate the actual CDFAC)
            tmp_data.rename(columns={"CDFAC": "CDFAC_curr"}, inplace=True)

            # Add exist and WDFAC_curr column
            for col in ["WDFAC_curr", "exists"]:
                tmp_data[col] = self.context.schedule.perforation_data.loc[
                    tmp_data.index, col
                ].values

            # Add current WDFAC data to tmp_data from well_data
            tmp_data.reset_index(inplace=True)
            tmp_data = tmp_data.merge(
                self.context.schedule.well_data[["WDFAC"]].rename(
                    columns={"WDFAC": "WDFAC_curr2"}
                ),
                left_on="well_id",
                right_index=True,
                how="left",
            )
            tmp_data.loc[tmp_data["exists"], "WDFAC_curr2"] = None
            tmp_data.set_index(["well_id", "I", "J", "K"], inplace=True)

            # Merge WDFAC_curr and WDFAC_curr2 together
            tmp_data["WDFAC_curr"] = np.where(
                tmp_data["WDFAC_curr"].notnull(),
                tmp_data["WDFAC_curr"],
                np.where(
                    tmp_data["WDFAC_curr2"].notnull(), tmp_data["WDFAC_curr2"], None
                ),
            ).astype(np.float32)

            # Add WDFAC_curr and exists data to the main dataframe
            self.context.schedule.perforation_data.loc[tmp_data.index, "WDFAC_curr"] = (
                tmp_data["WDFAC_curr"].values
            )
            self.context.schedule.perforation_data.loc[tmp_data.index, "exists"] = True
            tmp_data.drop(columns=["WDFAC_curr", "WDFAC_curr2", "exists"], inplace=True)

            # Add COMPDAT data to the main dataframe
            self.context.schedule.perforation_data.loc[
                tmp_data.index, tmp_data.columns
            ] = tmp_data.values

            # Update WPIMULT
            self.context.schedule.perforation_data.loc[tmp_data.index, "WPIMULT"] = 1

        if (self._keyword == "COMPLUMP") and ("COMPLUMP" in timestamp_data):
            data = timestamp_data["COMPLUMP"].reset_index(names="well_id")

            # Check if well ids exist in perforation_data
            well_ids = data["well_id"].drop_duplicates()
            mask = ~well_ids.isin(
                self.context.schedule.perforation_data.index.get_level_values("well_id")
            )
            if sum(mask) > 0:
                msg = (
                    self._prefix()
                    + f"Found {sum(mask)} wells that are not in perforation data"
                )
                logger.error(msg)
                raise ContextError(msg)

            # Update the perforations df
            for well_id, group in data.groupby("well_id"):
                mask1 = (
                    self.context.schedule.perforation_data.index.get_level_values(
                        "well_id"
                    )
                    == well_id
                )

                for _, row in group.iterrows():
                    mask = self._accumulate_perf_mask(mask=mask1.copy(), row=row)
                    self.context.schedule.perforation_data.loc[mask, "COMPLUMP"] = row[
                        "COMPLUMP"
                    ]

        if (self._keyword == "WPIMULT") and ("WPIMULT" in timestamp_data):
            data = timestamp_data["WPIMULT"].reset_index(names="well_id")

            # Check if well ids exist in perforation_data
            well_ids = data["well_id"].drop_duplicates()
            mask = ~well_ids.isin(
                self.context.schedule.perforation_data.index.get_level_values("well_id")
            )
            if sum(mask) > 0:
                msg = (
                    self._prefix()
                    + f"Found {sum(mask)} wells that are not in perforation data"
                )
                logger.error(msg)
                raise ContextError(msg)

            # Update the perforations df
            for well_id, group in data.groupby("well_id"):
                mask1 = (
                    self.context.schedule.perforation_data.index.get_level_values(
                        "well_id"
                    )
                    == well_id
                )

                for _, row in group.iterrows():
                    WPIMULT = float(row["WPIMULT"])
                    mask = self._accumulate_perf_mask(mask=mask1.copy(), row=row)
                    for col in ["WPIMULT", "CTFAC", "CEKH"]:
                        self.context.schedule.perforation_data.loc[mask, col] = (
                            self.context.schedule.perforation_data.loc[
                                mask, col
                            ].astype(np.float32)
                            * WPIMULT
                        )

    ###################################################################################
    # Auxiliary functions for update (group data)

    @staticmethod
    def _create_processing_groups2(
        data: pd.DataFrame,
    ) -> List[Tuple[str, Union[pd.DataFrame, pd.Series]]]:
        """
        Create processing groups: consecutive non-wildcard rows are grouped together,
        pattern rows are processed individually.

        Args:
            data (pd.DataFrame):
                Dataframe to process

        Returns:
            List of tuples (group_type, group_data) where:
            - group_type: "batch", "pattern"
            - group_data: DataFrame slice or Series for the group
        """

        # Keep only the last row for each group (also remove NA groups)
        mask = ~(data.index.duplicated(keep="last") | data.index.isna())
        data2 = data.loc[mask]

        groups = []
        current_batch = []

        # Process using vectorized operations instead of iterrows
        group_ids = data2.index.to_series()
        is_pattern = ["*" in k for k in group_ids]

        for idx in range(len(data2)):

            if is_pattern[idx]:  # group_id == "*" or "ABOBA*"
                # Finish current batch if any
                if current_batch:
                    batch_data = data2.iloc[current_batch]
                    groups.append(("batch", batch_data))
                    current_batch = []
                # Add pattern as individual group
                groups.append(("pattern", data2.iloc[idx]))
            else:
                # Add to current batch
                current_batch.append(idx)

        # Finish final batch if any
        if current_batch:
            batch_data = data2.iloc[current_batch]
            groups.append(("batch", batch_data))

        return groups

    def _pre_validate_specific_groups(self, processing_groups: pd.DataFrame) -> None:
        """
        Pre-validate all specific groups to avoid individual lookups during processing.

        Args:
            processing_groups (List[Tuple[str, Union[pd.DataFrame, pd.Series]]]):
                List of tuples (group_type, group_data) where:
                - group_type: "batch" or "pattern"
                - group_data: DataFrame slice or Series for the group
        """

        all_specific_groups = []
        for group_type, group_data in processing_groups:
            if (group_type == "batch") and (len(group_data) > 0):
                all_specific_groups.append(group_data.copy())

        if all_specific_groups:
            specific_data = pd.concat(all_specific_groups)

            # Check if groups exist in group_data
            missing = ~specific_data.index.isin(self.context.schedule.group_data.index)
            if missing.any():
                missing_ids = specific_data.index[missing].tolist()
                msg = (
                    self._prefix()
                    + f"group_id(s) {missing_ids} not found in group_data"
                )
                logger.error(msg)
                raise ContextError(msg)

    def _process_groups_group(
        self,
        data: Union[pd.DataFrame, pd.Series],
        columns: pd.Index,
        is_pattern: bool = False,
    ):
        """
        Process a single groups group with optimized operations.
        """
        if is_pattern and not isinstance(data, pd.Series):
            msg = self._prefix() + f"data should be pd.Series when is_pattern = True"
            logger.error(msg)
            raise TypeError(msg)

        if self._keyword in [
            "NWATREM",
            "GECON",
            "GEFAC",
            "GCONSUMP",
            "NODEPROP",
            "GCONPROD",
            "COMPOFF",
        ]:
            if is_pattern:
                # Assumed that that '*' is always at the end
                pattern = data.index[0][:-1]
                mask = self.context.schedule.group_data.index.str.startswith(pattern)
            else:
                mask = data.index
            self.context.schedule.group_data.loc[mask, columns] = data.values

        else:
            msg = self._prefix() + f"Current keyword is not yet supported"
            logger.error(msg)
            raise NotImplementedError(msg)

    ###################################################################################
    # Auxiliary functions for update (well data)

    @staticmethod
    def _create_processing_groups(
        data: pd.DataFrame,
    ) -> List[Tuple[str, Union[pd.DataFrame, pd.Series]]]:
        """
        Create processing groups: consecutive non-wildcard rows are grouped together,
        wildcard and pattern rows are processed individually.

        Args:
            data (pd.DataFrame):
                Dataframe to process

        Returns:
            List of tuples (group_type, group_data) where:
            - group_type: "batch", "wildcard", or "pattern"
            - group_data: DataFrame slice or Series for the group
        """
        groups = []
        current_batch = []

        # Process using vectorized operations instead of iterrows
        well_ids = data.index.to_series()
        is_wildcard = well_ids == "*"

        for idx in range(len(data)):

            if is_wildcard.iloc[idx]:  # well_id == "*"
                # Finish current batch if any
                if current_batch:
                    batch_data = data.iloc[current_batch]
                    groups.append(("batch", batch_data))
                    current_batch = []
                # Add wildcard as individual group
                groups.append(("wildcard", data.iloc[idx]))
            else:
                # Add to current batch
                current_batch.append(idx)

        # Finish final batch if any
        if current_batch:
            batch_data = data.iloc[current_batch]
            groups.append(("batch", batch_data))

        return groups

    def _pre_validate_specific_wells(self, processing_groups: pd.DataFrame) -> None:
        """
        Pre-validate all specific wells to avoid individual lookups during processing.

        Args:
            processing_groups (List[Tuple[str, Union[pd.DataFrame, pd.Series]]]):
                List of tuples (group_type, group_data) where:
                - group_type: "batch", "wildcard", or "pattern"
                - group_data: DataFrame slice or Series for the group
        """

        all_specific_wells = []
        for group_type, group_data in processing_groups:
            if group_type == "batch":
                if "*" in group_data.index:
                    specific_wells = group_data[
                        ~group_data.index.str.contains("*", na=False)
                    ]
                else:
                    specific_wells = group_data.copy()
                if len(specific_wells) > 0:
                    all_specific_wells.append(specific_wells)

        if all_specific_wells:
            specific_data = pd.concat(all_specific_wells)

            # Check if well_ids exist in well_data
            missing_wells = ~specific_data.index.isin(
                self.context.schedule.well_data.index
            )
            if missing_wells.any():
                missing_well_ids = specific_data.index[missing_wells].tolist()
                msg = (
                    self._prefix()
                    + f"well_id(s) {missing_well_ids} not found in well_data"
                )
                logger.error(msg)
                raise ContextError(msg)

            # Check if wells exist (batch query)
            existing_wells_mask = self.context.schedule.well_data.loc[
                specific_data.index, "exists"
            ]
            non_existing_wells = specific_data.index[~existing_wells_mask]
            if len(non_existing_wells) > 0:
                msg = (
                    self._prefix()
                    + f"well_id(s) {non_existing_wells.tolist()} do not yet exist in well_data"
                )
                logger.error(msg)
                raise ContextError(msg)

    def _process_wells_group(
        self,
        data: Union[pd.DataFrame, pd.Series],
        columns: pd.Index,
        is_wildcard: bool = False,
    ):
        """
        Process a single well group with optimized operations.
        """
        if is_wildcard and not isinstance(data, pd.Series):
            msg = self._prefix() + f"data should be pd.Series when is_wildcard = True"
            logger.error(msg)
            raise TypeError(msg)

        if self._keyword == "WDFAC":
            if is_wildcard:
                self.context.schedule.well_data.loc[:, columns] = data.values
                self.context.schedule.perforation_data["WDFAC_curr"] = data["WDFAC"]
            else:
                self.context.schedule.well_data.loc[data.index, columns] = data.values
                for idx in range(len(data)):
                    well_id = data.index[idx]
                    wdfac_value = float(data.iloc[idx]["WDFAC"])
                    mask = (
                        self.context.schedule.perforation_data.index.get_level_values(
                            "well_id"
                        )
                        == well_id
                    )
                    self.context.schedule.perforation_data.loc[mask, "WDFAC_curr"] = (
                        wdfac_value
                    )

        elif self._keyword in [
            "WEFAC",
            "WECON",
            "WVFPDP",
            "WVFPEXP",
            "WTEST",
            "WORKTHP",
        ]:
            if is_wildcard:
                self.context.schedule.well_data.loc[:, columns] = data.values
            else:
                self.context.schedule.well_data.loc[data.index, columns] = data.values

        elif self._keyword == "WELOPEN":
            if is_wildcard:
                self._handle_wildcard_well_condition(data, columns, True)
                self._handle_wildcard_perforation_condition(data)
            else:
                msg = (
                    self._prefix()
                    + f"WELOPEN can not yet be handled for specific wells"
                )
                logger.error(msg)
                raise NotImplementedError(msg)

        elif self._keyword in ["WCONPROD", "WCONHIST"]:
            if is_wildcard:
                self._handle_wildcard_well_condition(data, columns)
            else:
                self._handle_well_condition_batch(data, columns)
        else:
            msg = self._prefix() + f"Current keyword is not yet supported"
            logger.error(msg)
            raise NotImplementedError(msg)

    def _handle_wildcard_well_condition(
        self,
        row: pd.Series,
        columns: pd.Index,
        check_n_opened: bool = False,
    ) -> None:
        """
        Handle well condition updates for wildcard wells with vectorized operations.
        """
        if row["WSTAT"] not in ["OPEN", "SHUT", "STOP"]:
            msg = self._prefix() + f"WSTAT value {row['WSTAT']} is not supported"
            logger.error(msg)
            raise ValueError(msg)

        mask1 = self.context.schedule.well_data["exists"] == True

        if check_n_opened and (row["WSTAT"] == "OPEN"):
            mask1 &= self.context.schedule.well_data["n_opened"] >= 1

        else:
            if row["WSTAT"] == "OPEN":
                mask2 = self.context.schedule.well_data["WSTAT"].isin(["SHUT", "STOP"])
                self.context.schedule.well_data.loc[mask1 & mask2, "n_opened"] += 1
                self.context.schedule.well_data.loc[
                    mask1 & mask2, "recently_opened"
                ] = True

        if check_n_opened:
            self.context.schedule.well_data.loc[mask1, "WSTAT"] = row["WSTAT"]
        else:
            self.context.schedule.well_data.loc[mask1, columns] = row.values

    def _handle_well_condition_batch(
        self,
        batch_data: pd.DataFrame,
        columns: pd.Index,
    ) -> None:
        """
        Handle well condition updates for a batch of specific wells using vectorized operations.
        """
        # Validate all WSTAT values at once
        invalid_conditions = ~batch_data["WSTAT"].isin(["OPEN", "SHUT", "STOP"])
        if invalid_conditions.any():
            invalid_wells = batch_data.index[invalid_conditions].tolist()
            invalid_values = batch_data.loc[invalid_conditions, "WSTAT"].tolist()
            msg = (
                self._prefix()
                + f"WSTAT values {invalid_values} for wells {invalid_wells} are not supported"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Handle opening wells - batch operation
        opening_wells = batch_data[batch_data["WSTAT"] == "OPEN"]
        if len(opening_wells) > 0:
            # Get current conditions for opening wells
            current_conditions = self.context.schedule.well_data.loc[
                opening_wells.index, "WSTAT"
            ]
            # Find wells that are currently SHUT or STOP and being opened
            wells_to_increment = current_conditions.isin(["SHUT", "STOP"])
            if wells_to_increment.any():
                wells_to_update = opening_wells.index[wells_to_increment]
                self.context.schedule.well_data.loc[wells_to_update, "n_opened"] += 1
                self.context.schedule.well_data.loc[
                    wells_to_update, "recently_opened"
                ] = True

        # Batch update all well data
        new_cols = list(set(columns) - set(self.context.schedule.well_data.columns))
        if new_cols:
            self.context.schedule.well_data[new_cols] = None
        self.context.schedule.well_data.loc[batch_data.index, columns] = (
            batch_data.values
        )

    ###################################################################################
    # Auxiliary functions for update (perforation data)

    def _handle_wildcard_perforation_condition(self, row: pd.Series) -> None:
        if row["WSTAT"] not in ["OPEN", "SHUT", "STOP"]:
            msg = self._prefix() + f"WSTAT value {row['WSTAT']} is not supported"
            logger.error(msg)
            raise ValueError(msg)

        mask = self.context.schedule.perforation_data["exists"] == True
        mask = self._accumulate_perf_mask(mask=mask, row=row)

        if sum(mask) == 0:
            msg = (
                self._prefix()
                + "No rows left to be modified due to non-existing combination of perforation specs."
            )
            logger.error(msg)
            raise ContextError(msg)

        self.context.schedule.perforation_data.loc[mask, "CSTAT"] = row["WSTAT"]

    ###################################################################################
    # Extra useful functions

    def reset(self, hard: bool = False) -> None:
        """
        Resets the ContextManager

        Args:
            hard (bool):
                Whether to fully reset the ContextManager including
                non-schedule data. Defaults to False
        """
        msg = "Do not use reset since it is not working now"
        logger.error(msg)
        raise NotImplementedError(msg)
        # prefix = "Soft"
        # if hard:
        #     prefix = "Hard"
        #     self.context.schedule = None
        # logger.info(f"------------> {prefix} reset of the ContextManager ...")
        # self._initialize()
        # logger.info("<------------ Reset the ContextManager")

    def multistep(self, end_timestamp: Optional[Union[str, datetime]] = None) -> None:
        """
        Performs multiple steps up to the provided end_timestamp.
        If end_timestamp is not provided, steps are performed up to the end.

        Args:
            end_timestamp (Optional[Union[str, datetime]], optional):
                Ending timestamp. Defaults to None.
        """

        if end_timestamp is None:
            end_timestamp = max(self.context.schedule.timestamps)
        elif isinstance(end_timestamp, str):
            try:
                end_timestamp = pd.to_datetime(end_timestamp)
            except Exception as e:
                msg = f"Unable to transform end_timestamp '{end_timestamp}' to datetime"
                logger.error(msg)
                raise Exception(msg) from e

        if end_timestamp not in self.context.schedule.timestamps:
            msg = f"end_timestamp {end_timestamp} is not in valid timestamps"
            logger.error(msg)
            raise ContextError(msg)

        if self.context.schedule.timestamp is not None:
            if end_timestamp <= self.context.schedule.timestamp:
                msg = (
                    f"Provided timestamp {end_timestamp} has been already reached "
                    f"(current timestamp: {self.context.schedule.timestamp})"
                )
                logger.warning(msg)
                return

            n_iters = len(
                [
                    ts
                    for ts in self.context.schedule.timestamps
                    if (ts <= end_timestamp) and (ts > self.context.schedule.timestamp)
                ]
            )
        else:
            n_iters = len(
                [ts for ts in self.context.schedule.timestamps if (ts <= end_timestamp)]
            )

        for _ in range(n_iters):
            self.step()

    def accumulate(self) -> Dict[DatafileGroups, pd.DataFrame]:
        """
        Accumulates the data for all timestamps and each
        group in DatafileGroups.

        Returns:
            Dict[DatafileGroups, pd.DataFrame]:
                Accumulated data
        """

        # Check if the current timestamp is an initial one
        if self.context.schedule.timestamp != None:
            msg = (
                self._prefix()
                + f"Context is not initial state. Use .reset() to reinitialize it."
            )
            logger.error(msg)
            raise ContextError(msg)

        # Storage
        data = {gr: [] for gr in list(DatafileGroups)}

        # Accumulate data
        for ts in self.context.schedule.timestamps:
            self.step()
            flag = self._is_restart_timestamp()
            for group in data:
                group_name = group.value
                if group_name in ("graph", "vfp", "udq"):
                    continue
                data[group].append(
                    getattr(self.context.schedule, f"{group_name}_data").reset_index()
                )
                data[group][-1]["timestamp"] = ts
                data[group][-1]["is_restart_model_data"] = flag

        # Concatenate or just add data
        for group in data:
            if group.value == "udq":
                data[group] = self.context.schedule.udq_data
                data[group].final_update()
            elif group.value == "vfp":
                data[group] = self.context.schedule.vfp_data
                data[group].final_update()
            else:
                data[group] = pd.concat(data[group], axis=0, ignore_index=True)

        # Keep only perforation within active blocks
        data[DatafileGroups.perforation] = data[DatafileGroups.perforation].query(
            "ACTNUM == 1"
        )

        # Add extra identifier column
        group = DatafileGroups.perforation
        data[group]["well_IJK"] = (
            data[group]["well_id"].astype("string[pyarrow]")
            + "-"
            + data[group]["I"].astype("string[pyarrow]")
            + "_"
            + data[group]["J"].astype("string[pyarrow]")
            + "_"
            + data[group]["K"].astype("string[pyarrow]")
        )

        # Final adjustments
        for group, kws, cols_to_remove in (
            (DatafileGroups.edge, ["BRANPROP", "NETCOMPA"], []),
            (
                DatafileGroups.group,
                [
                    "NWATREM",
                    "NODEPROP",
                    "COMPOFF",
                    "GCONSUMP",
                    "GCONPROD",
                    "GECON",
                    "GEFAC",
                ],
                [],
            ),
            (
                DatafileGroups.well,
                [
                    "WDFAC",
                    "WEFAC",
                    "WECON",
                    "WVFPDP",
                    "WVFPEXP",
                    "WTEST",
                    "WORKTHP",
                    "WCONPROD",
                    "WELSPECS",
                ],
                [],
            ),
            (
                DatafileGroups.perforation,
                ["WPIMULT", "COMPLUMP", "COMPDAT"],
                ["COMPDAT_curr", "WDFAC_curr", "CDFAC_curr", "Id", "ACTNUM"],
            ),
        ):
            for col in data[group]:
                if data[group][col].isnull().sum() == 0:
                    continue
                fill_value = (
                    0 if pd.api.types.is_numeric_dtype(data[group][col]) else "0"
                )
                data[group][col] = data[group][col].fillna(fill_value)

            self._adjust_dtypes(
                table=data[group],
                keywords=kws,
                use_initial_dtypes=True,
                use_secondary_dtypes=True,
                add_default_value=False,
                skip_identifiers=False,
                skip_non_existing=True,
            )
            data[group].drop(columns=cols_to_remove, inplace=True)

        return data

    ###################################################################################
    # Functions to create class instance from different kind of input data

    @classmethod
    def from_parsed_content(
        cls,
        content: Union[Path, ParsedContent] = None,
        context: Optional[Union[Path, ContextContent]] = None,
        verbose: int = 1,
    ) -> "ContextManager":
        """
        Initializes context manager from either a pkl file with ParsedContent
        or instance of a ParsedContent. If both specified, instance of a
        ParsedContent is used for initialization.

        Args:
            content (Optional[Union[Path, ParsedContent]], optional):
                ParsedContent instance with the data or path to corresponding .pkl file.
                Defaults to None.
            context (Optional[Union[Path, ContextContent]], optional):
                ContextContent instance with possibly some data or path to corresponding .pkl file.
                Schedule data would be ignored and overwrited.
                Defaults to None.
            verbose (int):
                Verbosity level. Defaults to 1.

        Raises:
            TypeError:
                If an argument passed is of a wrong type

        Returns:
            ContextManager:
                Initialized context manager.
        """
        if not (isinstance(content, ParsedContent) or isinstance(content, Path)):
            msg = f"content must be a ParsedContent object or Path to .pkl file, got {type(content)}"
            logger.error(msg)
            raise TypeError(msg)

        if (context is not None) and not (
            isinstance(context, ContextContent) or isinstance(context, Path)
        ):
            msg = f"context must be a ContextContent object or Path to .pkl file, got {type(context)}"
            logger.error(msg)
            raise TypeError(msg)

        if isinstance(content, Path):
            content = read_pkl(path=content)

        if isinstance(context, Path):
            context = read_pkl(path=context)

        return cls(content=content, context=context, verbose=verbose)

    @classmethod
    def from_datafile(
        cls,
        data_dir: Path,
        rel_file_path: Path,
        verbose: int = 1,
    ) -> "ContextManager":
        """
        Initializes context manager from datafile.

        Args:
            data_dir (Path):
                Path to a directory with the datafile and all
                files that are specified in the datafile
            rel_file_path (Path):
                Path to the datafile (relative to the data_dir)
            verbose (int):
                Verbosity level. Defaults to 1.

        Returns:
            ContextManager:
                Initialized context manager.
        """
        parser = MainParser(data_dir=data_dir, verbose=verbose)
        content = parser.read(rel_file_path=rel_file_path)
        return cls(content=content, verbose=verbose)
