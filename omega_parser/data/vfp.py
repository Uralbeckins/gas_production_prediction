import warnings

warnings.filterwarnings("ignore")

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ..logger import logger


class VFPVariableDefinition(BaseModel):
    """
    Class to store information about variables
    used to define the VFP table.
    """

    FLO: Literal["OIL", "LIQ", "GAS"] = Field(
        description="Type of fluid for production",
    )
    WFR: Literal["WOR", "WCT", "WGR"] = Field(
        description="Water factor rate type",
    )
    GFR: Literal["GOR", "GLR", "OGR"] = Field(
        description="Gas factor rate type",
    )
    THP: Literal["THP"] = Field(
        description="Tubing head pressure",
        default="THP",
    )
    ALQ: Literal["GRAT", "IGLR", "PUMP", "COMP"] = Field(
        description="Type of ALQ",
        default="GRAT",
    )
    BHP: Literal["BHP"] = Field(
        description="Bottom hole pressure",
        default="BHP",
    )


class VFPVariableValues(BaseModel):
    """
    Class to store values of variables
    used to define the VFP table.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    FLO: np.array = Field(description="FLO values")
    WFR: np.array = Field(description="WFR values")
    GFR: np.array = Field(description="GFR values")
    THP: np.array = Field(description="THP values")
    ALQ: np.array = Field(description="ALQ values")
    BHP: np.array = Field(description="BHP values")


class VFPTable(BaseModel):
    """
    Class to store a single VFP table
    """

    table_id: str = Field(description="Table id")
    depth: Union[float, int] = Field(description="Depth at which the table is defined")
    metrics_system: Literal["METRIC", "FIELD"] = Field(description="Metric system")
    variables: VFPVariableDefinition = Field(
        description="Definition of variables used in the table"
    )
    values: VFPVariableValues = Field(
        description="Values of variables used in the table"
    )

    @classmethod
    def from_lines(cls, lines: List[str]) -> "VFPTable":
        """
        Initializes a VFPTable from raw lines (almost).

        Args:
            lines (List[str]):
                Definition of VFP table in text form.

        Returns:
            VFPTable:
                Initialized VFPTable.
        """

        def _parse_numeric_line(line: str) -> np.ndarray:
            """
            Parse a line containing numeric values into a numpy array.

            Args:
                line (str):
                    Line containing space-separated numeric values.

            Returns:
                np.ndarray:
                    Array of parsed numeric values.
            """
            return np.array(list(map(float, line.split())), dtype=np.float32)

        # Info line
        parts = lines[0].split("'")
        for i in range(1, len(parts), 2):
            if parts[i].strip() == "":
                parts[i] = "None"
        info_line = "'".join(parts).replace("'", "").split()

        table_id = str(info_line[0])
        depth = float(info_line[1])
        metrics_system = info_line[7]
        vars = {}
        for name, i in zip(
            ["FLO", "WFR", "GFR", "THP", "ALQ", "BHP"], [2, 3, 4, 5, 6, 8]
        ):
            if info_line[i] != "None":
                vars[name] = info_line[i]

        variables = VFPVariableDefinition(**vars)
        values = {}
        values["FLO"] = _parse_numeric_line(lines[1])
        values["THP"] = _parse_numeric_line(lines[2])
        values["WFR"] = _parse_numeric_line(lines[3])
        values["GFR"] = _parse_numeric_line(lines[4])
        values["ALQ"] = _parse_numeric_line(lines[5])

        N_THP = 1
        for k, vals in values.items():
            if k != "FLO":
                N_THP *= len(vals)
        values["BHP"] = []

        for i in range(N_THP):
            values["BHP"].append(_parse_numeric_line(lines[6 + i])[4:])
        values["BHP"] = np.array(values["BHP"])

        values = VFPVariableValues(
            FLO=values["FLO"],
            WFR=values["WFR"],
            GFR=values["GFR"],
            THP=values["THP"],
            ALQ=values["ALQ"],
            BHP=values["BHP"],
        )

        return cls(
            table_id=table_id,
            depth=depth,
            metrics_system=metrics_system,
            variables=variables,
            values=values,
        )


class VFPTables:
    """
    Class to store multiple VFP tables.
    """

    def update(self, table: VFPTable) -> None:
        """
        Updates a current VFP table or adds a new one.

        Args:
            table (VFPTable):
                A table to add.
        """
        if not isinstance(table, VFPTable):
            msg = f"(UPDATE) table must be an instance of VFPTable, got '{type(table)}'"
            logger.error(msg)
            raise TypeError(msg)
        setattr(self, table.table_id, table)

    def delete(self, table_id: str) -> None:
        """
        Deletes a VFP table if it exists.

        Args:
            table_id (str):
                VFP table id.
        """
        if not isinstance(table_id, str):
            msg = f"(DELETE) table_id must be str, got '{type(table_id)}'"
            logger.error(msg)
            raise TypeError(msg)
        if hasattr(self, table_id):
            delattr(self, table_id)
        else:
            msg = f"(DELETE) table with table_id '{table_id}' does not exist"
            logger.error(msg)
            raise AttributeError(msg)

    def get(self, table_id: str) -> VFPTable:
        """
        Returns a VFP table given the table_id.

        Args:
            table_id (str):
                VFP table id.

        Returns:
            VFPTable:
                VFP table for the given table_id
        """
        if not isinstance(table_id, str):
            msg = f"(GET) table_id must be str, got '{type(table_id)}'"
            logger.error(msg)
            raise TypeError(msg)
        if hasattr(self, table_id):
            return getattr(self, table_id)
        else:
            msg = f"(GET) table with table_id '{table_id}' does not exist"
            logger.error(msg)
            raise AttributeError(msg)

    def get_table_ids(self) -> List[str]:
        """
        Returns a list of table ids for tables that are stored.

        Returns:
            List[str]:
                List with table ids.
        """
        return list(self.__dict__.keys())


@dataclass
class VFPData:
    """
    Special dataclass to store VFP data for all timestamps
    with a fast and easy access to actual expression for each
    VFP at each timestamps
    """

    _vfp_ids_dict: dict = field(default_factory=dict)
    vfp_tables: List[VFPTable] = field(default_factory=list)
    _all_ids: set = field(default_factory=set)
    vfp_ids: pd.DataFrame = None

    def update(self, timestamp: datetime, tables: Optional[VFPTables] = None) -> None:
        """
        Updates the current vfp data with optionally new data from a new
        timestamp - otherwise the VFP data from previous timestamp is
        prolonged to the new timestamp

        Args:
            timestamp (datetime):
                New timestamp
            tables (Optional[Dict[str, Any]], optional):
                VFPs defined at the new timestamp. Defaults to None.
        """

        if timestamp not in self._vfp_ids_dict:
            self._vfp_ids_dict[timestamp] = {id: None for id in self._all_ids}

        if tables is not None:
            ids = tables.get_table_ids()
            self._all_ids.update(ids)

            prev_len = len(self.vfp_tables)
            tables_list = [tables.get(t) for t in ids]
            self.vfp_tables.extend(tables_list)
            new_indices = list(range(prev_len, prev_len + len(tables_list)))

            for table_id, index in zip(ids, new_indices):
                self._vfp_ids_dict[timestamp][table_id] = index

    def final_update(self):
        """
        Transforms accumulated VFP data to the appropriate format
        """

        if self._vfp_ids_dict is not None:
            if not self._vfp_ids_dict:
                self.vfp_ids = pd.DataFrame(
                    index=pd.Index([], name="dt"),
                    columns=pd.Index(list(self._all_ids), name="VFP_id"),
                )
            else:
                self.vfp_ids = (
                    pd.DataFrame.from_dict(self._vfp_ids_dict, orient="index")
                    .fillna(None)
                    .astype(pd.UInt16Dtype)
                )
            self.vfp_ids.ffill(axis=0, inplace=True)
            self._vfp_ids_dict = None
