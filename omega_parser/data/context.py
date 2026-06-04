"""Data structure for context data."""

from datetime import datetime
from typing import *

import networkx as nx
import pandas as pd
from pydantic import BaseModel

from ..logger import logger
from .udq import UDQData
from .vfp import VFPData

#############################################################################
### ContextManager related data structures


class BaseContext(BaseModel):

    model_config = {"arbitrary_types_allowed": True}


class NonScheduleContextContent(BaseContext):
    """
    Stores the context of TNavigator model for non-schedule data

    Attributes:
        grid_specs(Optional[pd.DataFrame], optional):
            Dataframe with grid specs data. Defaults to None
    """

    RUNSPEC: Dict[str, Any] = {}
    GRID: Optional[pd.DataFrame] = None
    EDIT: Dict[str, Any] = {}
    PROPS: Dict[str, Any] = {}
    REGIONS: Dict[str, Any] = {}
    SOLUTION: Dict[str, Any] = {}
    SUMMARY: Dict[str, Any] = {}


class ScheduleContextContent(BaseContext):
    """
    Stores the context of TNavigator model for schedule data.

    Attributes:
        udq_data (UDQData):
            Accumulated udq data for all timestamps
        vfp_data (VFPData):
            Accumualtes vfp data for all timestamps
        history_graph (nx.DiGraph):
            Stores full graph defined with GRUPTREE and BRANPROP in history.
            Default to empty nx.DiGraph.
        forecast_graph (nx.DiGraph):
            Stores full graph defined with GRUPTREE and BRANPROP in forecast.
            Takes into account new `paths` from `history_graph`.
            Default to empty nx.DiGraph.
        edge_data (Optional[pd.DataFrame], optional):
            Dataframe with edges features. Defaults to None
        group_data (Optional[pd.DataFrame], optional):
            Dataframe with group features. Defaults to None
        well_data (Optional[pd.DataFrame], optional):
            Dataframe with well data. Defaults to None
        perforation_data (Optional[pd.DataFrame], optional):
            Dataframe with perforation data. Defaults to None

        n_iter (int):
            Schedule iteration number. Defaults to 0.
        timestamp (Optional[Union[Literal["pre", "post"], datetime]], optional):
            Current timestamp. Defaults to None.
        timestamps (List[datetime]):
            List of timestamps to iterate on.
            Defaults to empty list

    """

    n_iter: int = 0
    timestamp: Optional[Union[Literal["pre", "post"], datetime]] = None
    timestamps: List[datetime] = []

    udq_data: UDQData = UDQData()
    vfp_data: VFPData = VFPData()
    history_graph: Dict[Literal["BRANPROP", "GRUPTREE"], nx.DiGraph] = {
        "BRANPROP": nx.DiGraph(),
        "GRUPTREE": nx.DiGraph(),
    }
    forecast_graph: Dict[Literal["BRANPROP", "GRUPTREE", "merged"], nx.DiGraph] = {
        "BRANPROP": nx.DiGraph(),
        "GRUPTREE": nx.DiGraph(),
        "merged": nx.DiGraph(),
    }
    edge_data: Optional[pd.DataFrame] = None
    group_data: Optional[pd.DataFrame] = None
    well_data: Optional[pd.DataFrame] = None
    perforation_data: Optional[pd.DataFrame] = None

    def clean_schedule_data(self) -> None:

        self.n_iter = 0
        self.timestamp = None
        self.timestamps = []

        self.udq_data = UDQData()
        self.vfp_data = VFPData()
        self.history_graph = {
            "BRANPROP": nx.DiGraph(),
            "GRUPTREE": nx.DiGraph(),
        }
        self.forecast_graph = {
            "BRANPROP": nx.DiGraph(),
            "GRUPTREE": nx.DiGraph(),
            "merged": nx.DiGraph(),
        }

        self.edge_data = None
        self.group_data = None
        self.well_data = None
        self.perforation_data = None


class ContextContent(BaseContext):
    """
    Stores the context of TNavigator model.

    Attributes:
        history (NonScheduleContextContent):
            Holds non-schedule history data.
        forecast (NonScheduleContextContent):
            Holds non-schedule forecast data.
        schedule (NonScheduleContextContent):
            Holds schedule data (history + forecast).
    """

    history: NonScheduleContextContent = NonScheduleContextContent()
    forecast: NonScheduleContextContent = NonScheduleContextContent()
    schedule: ScheduleContextContent = ScheduleContextContent()
