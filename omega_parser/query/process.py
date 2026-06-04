"""Query processing module for TNavigator simulation event handling.

This module provides comprehensive query processing capabilities for TNavigator
simulation events, including query validation, data transformation, and
integration with baseline simulation contexts.
"""

from copy import copy
from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd

from ..data import EventsRegistry, ParsedContent, Timestamp
from ..errors import *
from ..logger import logger
from ..parsers.keyword_parsers import get_keyword_parsers
from ..parsers.settings import kw_sections


class QueryProcessor:
    """
    Query processor for TNavigator simulation event handling.

    Processes event queries from Excel files or DataFrames, validates them
    against event registries, and integrates the resulting data with baseline
    simulation contexts.

    Attributes:
        kw_parsers: Dictionary of keyword parsers for data processing.
        events_registry (EventsRegistry): Registry of available events and their configurations.
    """

    def __init__(self, paths: List[Path]) -> None:
        """
        Initialize the query processor with event schema paths.

        Args:
            paths (List[Path]): List of paths to event schema files.
        """

        self.kw_parsers = get_keyword_parsers(verbose=0)
        self.events_registry = EventsRegistry.from_field_events(paths=paths)

    def process_df(
        self, field_alias: str, query: pd.DataFrame
    ) -> Dict[datetime, Dict[str, Dict[str, Any]]]:
        """
        Process a query DataFrame into event data structure.

        Args:
            field_alias (str): Field identifier for event lookup.
            query (pd.DataFrame): Query DataFrame with event specifications.

        Returns:
            Dict[datetime, Dict[str, Dict[str, Any]]]:
                Nested dictionary mapping timestamps to keyword data with ffill flags.
        """

        self.events_registry.validate_query(
            field_alias=field_alias,
            query=query,
        )

        query["event_date"] = pd.to_datetime(query["event_date"])

        # Keep only enabled events
        query_enabled = query.query("is_enabled == True")

        output = {}

        for event_id, group in query_enabled.groupby("event_id"):

            ffill = self.events_registry.schema[field_alias].events[event_id].ffill
            repeat_freq = (
                self.events_registry.schema[field_alias].events[event_id].repeat_freq
            )

            date = group["event_date"].iloc[0]

            if date not in output:
                output[date] = {}

            group.dropna(subset=["param_name"], axis=0, inplace=True)

            params = None
            if len(group) > 0:
                params = pd.Series(
                    index=group["param_name"].values,
                    data=group["param_value"].values,
                ).to_dict()

            data = (
                self.events_registry.schema[field_alias]
                .events[event_id]
                .template.get_data(params=params)
            )

            for keyword, v in data.items():

                output[date][keyword] = {
                    "data": v,
                    "ffill": ffill,
                    "repeat_freq": repeat_freq,
                }

        return output

    def process_excel(
        self, field_alias: str, path: Path
    ) -> Dict[datetime, Dict[str, Dict[str, Any]]]:
        """
        Process an Excel file containing event queries.

        Args:
            field_alias (str): Field identifier for event lookup.
            path (Path): Path to Excel file with query data.

        Returns:
            Dict[datetime, Dict[str, Dict[str, Any]]]:
                Processed event data structure.

        Raises:
            FileNotFoundError: If path is a directory instead of a file.
            RuntimeError: If file is not an Excel file (.xlsx).
        """

        if not isinstance(path, Path):
            msg = f"path must be Path, got {type(path)}"
            logger.error(msg)
            raise TypeError(msg)

        if path.is_dir():
            msg = f"path must be a path to a file, got: {path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if path.suffix != ".xlsx":
            msg = f"path must be a path to an excel file, got: {path.name}"
            logger.error(msg)
            raise RuntimeError(msg)

        query = pd.read_excel(path)
        query = query.replace({np.nan: None})

        return self.process_df(field_alias=field_alias, query=query)

    def add_data_to_baseline_context(
        self,
        context: ParsedContent,
        query_data: Dict[datetime, Dict[str, Dict[str, Any]]],
    ) -> ParsedContent:
        """
        Integrate query data into a baseline simulation context.

        Args:
            context (ParsedContent): Baseline simulation context to modify.
            query_data (Dict[datetime, Dict[str, Dict[str, Any]]]):
                Query data to integrate.

        Returns:
            ParsedContent: New context with query data integrated.

        Raises:
            TypeError: If context is not ParsedContent or timestamp data has wrong type.
            ContextError: If context has invalid structure or timestamps.
            ValueError: If keywords are invalid for SCHEDULE section.
        """

        if not isinstance(context, ParsedContent):
            msg = f"Baseline context must be an instance of ParsedContent, got {type(context)}"
            logger.error(msg)
            raise TypeError(msg)

        scenario_context = context.model_copy(deep=True)

        if len(scenario_context.SCHEDULE) == 0:
            msg = "Baseline context has empty SCHEDULE data"
            logger.error(msg)
            raise ContextError(msg)

        for ts, ts_data in query_data.items():
            if not isinstance(ts, datetime):
                msg = f"{ts} | Timestamp must be a datetime, got {type(ts)}"
                logger.error(msg)
                raise TypeError(msg)

            if ts not in scenario_context.SCHEDULE:
                msg = f"{ts} | Timestamp is not in SCHEDULE data"
                logger.error(msg)
                raise ContextError(msg)

            if not isinstance(ts_data, dict):
                msg = f"{ts} | Timestamp data must be a dict, got {type(ts_data)}"
                logger.error(msg)
                raise TypeError(msg)

            for kw, kw_data in ts_data.items():

                if kw not in kw_sections:
                    msg = f"{ts} | {kw} | Passed and invalid keyword"
                    logger.error(msg)
                    raise ValueError(msg)

                if "SCHEDULE" not in kw_sections[kw]:
                    msg = f"{ts} | {kw} | Passed keyword is not from SCHEDULE section"
                    logger.error(msg)
                    raise ContextError(msg)

                timestamps = [ts]
                if kw_data["ffill"]:
                    timestamps = [ts_ for ts_ in scenario_context.SCHEDULE if ts_ >= ts]

                if isinstance(kw_data["repeat_freq"], int):
                    max_ts = max(list(scenario_context.SCHEDULE.keys()))
                    ts1 = copy(ts)
                    while True:
                        ts1 += pd.DateOffset(months=kw_data["repeat_freq"])
                        if ts1 > max_ts:
                            break
                        if ts1 not in scenario_context.SCHEDULE:
                            msg = (
                                f"{ts} | {kw} | Repeated timestamp {ts1} does not exist"
                            )
                            logger.error(msg)
                            raise ContextError(msg)
                        timestamps.append(ts1)

                for ts_ in timestamps:
                    ts__ = Timestamp()
                    ts__.update(ts_, verbose=False)
                    self.kw_parsers[kw]._update(
                        parsed_data=kw_data["data"],
                        current_data=scenario_context.SCHEDULE[ts_],
                        keywords_order=scenario_context.keywords_order,
                        section="SCHEDULE",
                        timestamp=ts__,
                    )

        return scenario_context

    def get_scenario_data(
        self, context: ParsedContent, field_alias: str, path: Path
    ) -> ParsedContent:
        """
        Generate scenario data by processing Excel query and integrating with baseline context.

        Args:
            context (ParsedContent): Baseline simulation context.
            field_alias (str): Field identifier for event lookup.
            path (Path): Path to Excel file with scenario query data.

        Returns:
            ParsedContent: Complete scenario context with query data integrated.
        """
        query_data = self.process_excel(field_alias=field_alias, path=path)
        return self.add_data_to_baseline_context(context=context, query_data=query_data)
