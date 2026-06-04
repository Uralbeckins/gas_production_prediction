"""DATA file parsing component"""

import gc
from datetime import datetime
from pathlib import Path
from typing import *

import networkx as nx
import numpy as np
import pandas as pd

from ....data.block import BlockData
from ....logger import get_logger
from ....utils.common import TempClassAttribute, check_missing, read_pkl, save_pkl
from ....utils.constant import IDENTIFIERS, MERGING_COLS_PIPELINE1
from ....utils.graph import (
    get_connectivity_matrix,
    get_parents_connectivity_matrix,
    get_roots,
)
from ....utils.math import bfill, ffill, interpolate, interpolate_gaps
from .base import BaseComponent

logger = get_logger("omega_parser.pipeline1")


class PreprocessingComponent(BaseComponent):
    """
    Component for preprocessing data parsed from .DATA file and
    RESULTS folder.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    ###################################################################################
    # Useful functions

    def _prefix(self) -> str:
        """
        Returns prefix to add when logging

        Returns:
            str:
                Prefix
        """
        prefix = [
            str(getattr(self, k))
            for k in ["_scenario", "_pipeline", "_func_pos"]
            if (hasattr(self, k)) and (k is not None)
        ]

        return ".".join(prefix) + " - "

    def error_catcher(func: Callable) -> Callable:
        """
        Decorator to catch errors where needed
        """

        def wrapper(self, *args, **kwargs):

            try:
                # check if all tables exist that are specified in kwargs
                if func.__name__ != "_read_data_source":
                    non_ex = [
                        v
                        for k, v in kwargs.items()
                        if ("table_name" in k) and (v not in self.tables)
                    ]
                    if non_ex:
                        msg = f"Some of the specified tables does not exist: {non_ex}"
                        logger.error(msg)
                        raise RuntimeError(msg)

                result = func(self, *args, **kwargs)
            except Exception as e:
                msg = (
                    self._prefix() + f"There was an error while calling {func.__name__}"
                )
                logger.error(msg)
                raise Exception(msg) from e
            return result

        return wrapper

    ###################################################################################
    # Processing functions

    @error_catcher
    def _delete_table(self, table_name: str) -> None:

        if table_name not in self.tables:
            msg = f"Table {table_name} can not be deleted since it does not exist"
            logger.error(msg)
            raise RuntimeError(msg)

        del self.tables[table_name]

    @error_catcher
    def _ffill(
        self,
        table_name: str,
        features: List[str],
        grouping_cols: Optional[List[str]] = None,
    ) -> None:
        """Fills in the gaps in a set of features via ffill method"""

        if isinstance(self.tables[table_name], pd.DataFrame):

            cols = [k for k in features if k not in self.tables[table_name].columns]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            cols = (
                [k for k in grouping_cols if k not in self.tables[table_name].columns]
                if grouping_cols
                else []
            )
            if cols:
                msg = f"Found {len(cols)} grouping_cols that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if grouping_cols:
                grouped = self.tables[table_name][grouping_cols + features].groupby(
                    grouping_cols
                )
            else:
                grouped = self.tables[table_name][features]

            for f in features:
                self.tables[table_name][f] = grouped[f].ffill()

        elif isinstance(self.tables[table_name], BlockData):

            cols = [k for k in features if k not in self.tables[table_name].features]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if grouping_cols is not None:
                msg = f"grouping_cols option is not supported when data is an instance of BlockData"
                logger.error(msg)
                raise ValueError(msg)

            indices = [self.tables[table_name].features.index(f) for f in features]
            self.tables[table_name].values[:, indices, :] = ffill(
                self.tables[table_name].values[:, indices, :], axis=0
            )
        else:

            msg = f"Unsupported table type: {type(self.tables[table_name])}"
            logger.error(msg)
            raise NotImplementedError(msg)

    @error_catcher
    def _bfill(
        self,
        table_name: str,
        features: List[str],
        grouping_cols: Optional[List[str]] = None,
    ) -> None:
        """Fills in the gaps in a set of features via bfill method"""

        if isinstance(self.tables[table_name], pd.DataFrame):

            cols = [k for k in features if k not in self.tables[table_name].columns]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            cols = (
                [k for k in grouping_cols if k not in self.tables[table_name].columns]
                if grouping_cols
                else []
            )
            if cols:
                msg = f"Found {len(cols)} grouping_cols that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if grouping_cols:
                grouped = self.tables[table_name][grouping_cols + features].groupby(
                    grouping_cols
                )
            else:
                grouped = self.tables[table_name][features]

            for f in features:
                self.tables[table_name][f] = grouped[f].bfill()

        elif isinstance(self.tables[table_name], BlockData):

            cols = [k for k in features if k not in self.tables[table_name].features]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if grouping_cols is not None:
                msg = f"grouping_cols option is not supported when data is an instance of BlockData"
                logger.error(msg)
                raise ValueError(msg)

            indices = [self.tables[table_name].features.index(f) for f in features]
            self.tables[table_name].values[:, indices, :] = bfill(
                self.tables[table_name].values[:, indices, :], axis=0
            )
        else:

            msg = f"Unsupported table type: {type(self.tables[table_name])}"
            logger.error(msg)
            raise NotImplementedError(msg)

    @error_catcher
    def _replace(
        self,
        table_name: str,
        features: Dict[str, Dict[Any, Any]],
    ) -> None:
        """Replaces values in features"""

        if isinstance(self.tables[table_name], pd.DataFrame):
            for feat, mapper in features.items():
                self.tables[table_name][feat] = (
                    self.tables[table_name][feat]
                    .replace(mapper)
                    .astype(self.tables[table_name][feat].dtype)
                )

        else:
            raise TypeError(
                f"Table type {type(self.tables[table_name])} is not supported"
            )

    @error_catcher
    def _linear_interp(
        self,
        table_name: str,
        x: str,
        features: List[str],
        grouping_cols: Optional[List[str]] = None,
    ) -> None:
        """Fills in the gaps in a set of features via linear interpolation"""

        if isinstance(self.tables[table_name], pd.DataFrame):

            cols = [k for k in features if k not in self.tables[table_name].columns]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if x not in self.tables[table_name]:
                msg = f"x column does not exist in the data"
                logger.error(msg)
                raise ValueError(msg)

            cols = (
                [k for k in grouping_cols if k not in self.tables[table_name].columns]
                if grouping_cols
                else []
            )
            if cols:
                msg = f"Found {len(cols)} grouping_cols that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            self.tables[table_name].set_index(x, inplace=True)

            if grouping_cols:
                grouped = self.tables[table_name][grouping_cols + features].groupby(
                    grouping_cols
                )
            else:
                grouped = self.tables[table_name][features]

            for f in features:
                self.tables[table_name][f] = grouped[f].transform(interpolate)

        elif isinstance(self.tables[table_name], BlockData):

            cols = [k for k in features if k not in self.tables[table_name].features]
            if cols:
                msg = f"Found {len(cols)} features that does not exist in the data: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            if grouping_cols:
                msg = f"grouping_cols option is not supported when data is an instance of BlockData"
                logger.error(msg)
                raise ValueError(msg)

            indices = [self.tables[table_name].features.index(k) for k in features]

            timestamps = (
                pd.Series(self.tables[table_name].timestamps)
                - min(self.tables[table_name].timestamps)
            ).dt.total_seconds()

            self.tables[table_name].values[:, indices, :] = interpolate_gaps(
                data=self.tables[table_name].values[:, indices, :],
                timestamps=timestamps,
            )

    @error_catcher
    def _add_time(
        self,
        table_name: str,
    ) -> None:
        """Adds TIME column to the data overwriting existing ones"""

        if "dt" not in self.tables[table_name].columns:
            msg = f"`dt` does not exist in the data"
            logger.error(msg)
            raise ValueError(msg)

        self.tables[table_name]["TIME"] = (
            (self.tables[table_name]["dt"] - self.tables[table_name]["dt"].min())
            .dt.total_seconds()
            .fillna(0)
            .astype(np.float32)
            / 3600
            / 24
        )

    @error_catcher
    def _add_dtime(
        self, table_name: str, grouping_cols: Optional[List[str]] = None
    ) -> None:
        """Adds dTIME column to the data overwriting existing ones"""

        if "TIME" not in self.tables[table_name].columns:
            msg = f"`TIME` does not exist in the data"
            logger.error(msg)
            raise ValueError(msg)

        cols = (
            [k for k in grouping_cols if k not in self.tables[table_name].columns]
            if grouping_cols
            else []
        )
        if cols:
            msg = f"Found {len(cols)} grouping_cols that does not exist in the data: {cols}"
            logger.error(msg)
            raise ValueError(msg)

        if grouping_cols:
            self.tables[table_name]["dTIME"] = (
                self.tables[table_name].groupby(grouping_cols)["TIME"].diff().fillna(0)
            )
        else:
            self.tables[table_name]["dTIME"] = (
                self.tables[table_name]["TIME"].diff().fillna(0)
            )

    @error_catcher
    def _handle_conn_prod(
        self,
        group_table_name: str,
        edge_table_name: str,
        well_table_name: str,
        perf_table_name: str,
    ) -> None:
        """TODO"""

        for table_name, req_cols in [
            (group_table_name, ["group_id", "dt", "GEFF"]),
            (edge_table_name, ["parent_id", "child_id"]),
            (well_table_name, ["well_id", "dt", "WEFF"]),
            (perf_table_name, ["well_IJK", "dt", "well_id"]),
        ]:
            cols = [k for k in req_cols if k not in self.tables[table_name]]
            if cols:
                msg = f"Some of the required columns are missing for table `{table_name}`: {cols}"
                logger.error(msg)
                raise RuntimeError(msg)

        set1 = set(self.tables[group_table_name]["dt"].unique())
        set2 = set(self.tables[well_table_name]["dt"].unique())
        set3 = set(self.tables[perf_table_name]["dt"].unique())

        if len(set1 - set3) > 0:
            msg = f"Group table `{group_table_name}` has timestamps that are new to perf table `{perf_table_name}`"
            logger.error(msg)
            raise RuntimeError(msg)
        if len(set2 - set3) > 0:
            msg = f"Well table `{well_table_name}` has timestamps that are new to perf table `{perf_table_name}`"
            logger.error(msg)
            raise RuntimeError(msg)

        ### Get all nodes and edges (for groups & wells)
        edges = (
            self.tables[edge_table_name][["parent_id", "child_id"]]
            .drop_duplicates()
            .values.tolist()
        )
        nodes = (
            self.tables[group_table_name]["group_id"].unique().tolist()
            + self.tables[well_table_name]["well_id"].unique().tolist()
        )

        ### Create a graph
        G: nx.DiGraph = nx.from_edgelist(edgelist=edges, create_using=nx.DiGraph)

        ### Calculate connectivity matrices
        matrix = get_parents_connectivity_matrix(G, nodes_order=nodes)

        ### well to perf dim mapping
        well_to_perf = [
            nodes.index(k)
            for k in self.tables[perf_table_name].drop_duplicates(subset=["well_IJK"])[
                "well_id"
            ]
        ]

        ### Calculate timedelta
        timestamps = self.tables[perf_table_name]["dt"].unique().tolist()
        min_dt = self.tables[perf_table_name]["dt"].min()
        dt = np.diff(
            (self.tables[perf_table_name]["dt"].unique() - min_dt)
            .total_seconds()
            .astype(np.float32)
            / 3600
            / 24,
            prepend=0,
        )

        ### Retrieve GEFF and WEFF
        WGEFF = pd.concat(
            [
                (
                    self.tables[group_table_name]
                    .pivot(index="group_id", columns="dt", values="GEFF")
                    .reset_index(drop=True)
                ),
                (
                    self.tables[well_table_name]
                    .pivot(index="well_id", columns="dt", values="WEFF")
                    .reset_index(drop=True)
                ),
            ],
            axis=0,
        )

        ### Add missing timestamps
        new_timestamps = list(set(timestamps) - set(WGEFF.columns))
        if new_timestamps:
            WGEFF = (
                pd.concat([WGEFF, pd.DataFrame(columns=new_timestamps)], axis=1)
                .T.sort_index()
                .T.astype(np.float32)
                .bfill(axis=1)
            )

        ### Calculate WGEFFdT for each perforation
        WGEFFdT = (np.exp(matrix @ np.log(WGEFF.values)) @ np.diag(dt))[well_to_perf]

        ### Determine time groups
        time_groups = [0] + [
            timestamps.index(ts) + 1 for ts in self._timestamps[perf_table_name]
        ]

        ### mask initial timestamp
        mask2 = self.tables[perf_table_name]["dt"] == min_dt

        ### mask timestamps to keep
        mask = self.tables[perf_table_name]["dt"].isin(
            self._timestamps[perf_table_name]
        )

        ### process each phase
        for phase in ["G", "W", "O"]:
            prod_col, cum_prod_col = f"C{phase}PR", f"C{phase}PT"
            cols = [
                k
                for k in [prod_col, cum_prod_col]
                if k not in self.tables[perf_table_name]
            ]
            if cols:
                msg = (
                    f"Can not process phase {phase} since some of the required columns "
                    f"do not exist in perf table {perf_table_name}: {cols}"
                )
                logger.warning(msg)
                continue

            PRODxWGEFFdT = WGEFFdT * (
                self.tables[perf_table_name]
                .pivot(index="well_IJK", columns="dt", values=prod_col)
                .values
            )

            if time_groups[-1] == len(timestamps):
                dCUMPROD = np.add.reduceat(PRODxWGEFFdT, time_groups[:-1], axis=1)
                PROD = dCUMPROD / np.add.reduceat(WGEFFdT, time_groups[:-1], axis=1)
            else:
                dCUMPROD = np.add.reduceat(PRODxWGEFFdT, time_groups, axis=1)[:, :-1]
                PROD = dCUMPROD / np.add.reduceat(WGEFFdT, time_groups, axis=1)[:, :-1]

            for col, vals in ((prod_col, PROD), (cum_prod_col, dCUMPROD)):
                init = self.tables[perf_table_name].loc[mask2, col].values.tolist()
                self.tables[perf_table_name][col] = None
                self.tables[perf_table_name].loc[mask, col] = vals.T.flatten()
                self.tables[perf_table_name].loc[mask2, col] = init
                self.tables[perf_table_name][col] = self.tables[perf_table_name][
                    col
                ].astype(np.float32)

            self.tables[perf_table_name][cum_prod_col] = (
                self.tables[perf_table_name].groupby("well_IJK")[cum_prod_col].cumsum()
            )

    @error_catcher
    def _remove_features(self, table_name: str, features: List[str]) -> None:
        """Removes features from the data"""
        self.tables[table_name].drop(columns=features, inplace=True, errors="ignore")

    @error_catcher
    def _add_timestamps(
        self,
        table_name: str,
        id_cols: List[str],
        timestamps_to_keep: Union[Dict[str, Any], List[datetime]],
    ) -> None:
        """Adds timestamps defined in `timestamps_to_keep`"""

        if isinstance(self.tables[table_name], pd.DataFrame):

            if "dt" not in self.tables[table_name].columns:
                msg = f"`dt` does not exist in the data"
                logger.error(msg)
                raise ValueError(msg)

            cols = [k for k in id_cols if k not in self.tables[table_name].columns]
            if cols:
                msg = f"Some of the id_cols are missing: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            new_timestamps = self._get_new_timestamps(
                table_name=table_name,
                timestamps_to_keep=timestamps_to_keep,
                timetamps_orig=self.tables[table_name]["dt"].unique(),
            )

            if new_timestamps:
                self.tables[table_name] = pd.concat(
                    [
                        self.tables[table_name],
                        pd.DataFrame(
                            index=pd.Series(new_timestamps, name="dt"),
                            columns=self.tables[table_name][id_cols]
                            .set_index(id_cols)
                            .index.unique(),
                        )
                        .stack(id_cols)
                        .reset_index()
                        .drop(columns=0),
                    ],
                    axis=0,
                ).sort_values(by=["dt"] + id_cols)

        elif isinstance(self.tables[table_name], BlockData):

            new_timestamps = self._get_new_timestamps(
                table_name=table_name,
                timestamps_to_keep=timestamps_to_keep,
                timetamps_orig=self.tables[table_name].timestamps,
            )

            if new_timestamps:

                timestamps = self.tables[table_name].timestamps.copy()
                timestamps.extend(new_timestamps)

                indices = np.argsort(timestamps)
                timestamps = sorted(timestamps)

                self.tables[table_name].values = np.vstack(
                    [
                        self.tables[table_name].values,
                        np.ones(
                            (
                                len(new_timestamps),
                                self.tables[table_name].values.shape[1],
                                self.tables[table_name].values.shape[2],
                            )
                        ).astype(np.float32)
                        * np.nan,
                    ]
                )[indices]

                self.tables[table_name].timestamps = timestamps

        else:

            msg = f"Unsupported table type: {type(self.tables[table_name])}"
            logger.error(msg)
            raise NotImplementedError(msg)

    @error_catcher
    def _apply_time_filtering(self, table_name: str) -> None:
        """Applies time filtering"""

        if self._timestamps is None or (table_name not in self._timestamps):
            msg = f"Can not apply `_apply_time_filtering` since `_add_timestamps_to_keep` was not applied"
            logger.error(msg)
            raise ValueError(msg)

        if isinstance(self.tables[table_name], pd.DataFrame):

            if "dt" not in self.tables[table_name].columns:
                msg = f"`dt` does not exist in the data"
                logger.error(msg)
                raise ValueError(msg)

            self.tables[table_name] = self.tables[table_name].loc[
                self.tables[table_name]["dt"].isin(self._timestamps[table_name])
            ]

        elif isinstance(self.tables[table_name], BlockData):

            indices = [
                self.tables[table_name].timestamps.index(k)
                for k in self._timestamps[table_name]
            ]
            self.tables[table_name].values = self.tables[table_name].values[indices]
            self.tables[table_name].timestamps = self._timestamps[table_name].copy()

        else:

            msg = f"Unsupported table type: {type(self.tables[table_name])}"
            logger.error(msg)
            raise NotImplementedError(msg)

    @error_catcher
    def _handle_geff_weff(
        self,
        group_table_name: str,
        edge_table_name: str,
        well_table_name: str,
    ) -> None:
        """Recalculates GEFF and WEFF for a new timestamps set"""

        for table_name, req_cols in [
            (group_table_name, ["group_id", "dt", "GEFF"]),
            (edge_table_name, ["parent_id", "child_id"]),
            (well_table_name, ["well_id", "WEFF"]),
        ]:
            cols = [k for k in req_cols if k not in self.tables[table_name]]
            if cols:
                msg = f"Some of the required columns are missing for table {table_name}: {cols}"
                logger.error(msg)
                raise RuntimeError(msg)

        ### Get all nodes and edges (for groups & wells)
        edges = (
            self.tables[edge_table_name][["parent_id", "child_id"]]
            .drop_duplicates()
            .values.tolist()
        )
        nodes = (
            self.tables[group_table_name]["group_id"].unique().tolist()
            + self.tables[well_table_name]["well_id"].unique().tolist()
        )
        n_groups = self.tables[group_table_name]["group_id"].nunique()

        ### Create a graph
        G: nx.DiGraph = nx.from_edgelist(edgelist=edges, create_using=nx.DiGraph)

        ### Determine its root
        root = get_roots(G)[0]

        ### Calculate connectivity matrices
        matrix = get_connectivity_matrix(G, nodes, -1, 1, 0)
        matrix2 = get_parents_connectivity_matrix(G, nodes_order=nodes)

        ### Perform some precalculations
        timestamps = self.tables[group_table_name]["dt"].unique().tolist()
        min_dt = self.tables[group_table_name]["dt"].min()
        dt = np.diff(
            (self.tables[group_table_name]["dt"].unique() - min_dt)
            .total_seconds()
            .astype(np.float32)
            / 3600
            / 24,
            prepend=0,
        )
        WGEFF = np.vstack(
            [
                self.tables[group_table_name]
                .pivot(index="group_id", columns="dt", values="GEFF")
                .values,
                self.tables[well_table_name]
                .pivot(index="well_id", columns="dt", values="WEFF")
                .values,
            ]
        )
        X2 = np.exp(matrix2 @ np.log(WGEFF))
        X = X2 @ np.diag(dt)

        ### Process GEFF
        group_time_groups = [0] + [
            timestamps.index(ts) + 1 for ts in self._timestamps[group_table_name]
        ]
        if group_time_groups[-1] == len(timestamps):
            GEFF = np.exp(
                matrix @ np.log(np.add.reduceat(X, group_time_groups[:-1], axis=1))
            )
            GEFF[nodes.index(root)] /= np.add.reduceat(dt, group_time_groups[:-1])
        else:
            GEFF = np.exp(
                matrix @ np.log(np.add.reduceat(X, group_time_groups, axis=1)[:, :-1])
            )
            GEFF[nodes.index(root)] /= np.add.reduceat(dt, group_time_groups)[:-1]

        mask = self.tables[group_table_name]["dt"].isin(
            self._timestamps[group_table_name]
        )
        mask2 = self.tables[group_table_name]["dt"] == min_dt
        GEFF_init = self.tables[group_table_name].loc[mask2, "GEFF"].values.tolist()
        self.tables[group_table_name]["GEFF"] = None
        self.tables[group_table_name].loc[mask, "GEFF"] = (
            GEFF[:n_groups].T.flatten().astype(np.float32)
        )
        self.tables[group_table_name].loc[mask2, "GEFF"] = GEFF_init

        ### Process WEFF
        well_time_groups = [0] + [
            timestamps.index(ts) + 1 for ts in self._timestamps[well_table_name]
        ]
        if well_time_groups[-1] == len(timestamps):
            WEFF = np.exp(
                matrix @ np.log(np.add.reduceat(X, well_time_groups[:-1], axis=1))
            )
        else:
            WEFF = np.exp(
                matrix @ np.log(np.add.reduceat(X, well_time_groups, axis=1)[:, :-1])
            )

        mask = self.tables[well_table_name]["dt"].isin(
            self._timestamps[well_table_name]
        )
        mask2 = self.tables[well_table_name]["dt"] == min_dt
        WEFF_init = self.tables[well_table_name].loc[mask2, "WEFF"].values.tolist()
        self.tables[well_table_name]["WEFF"] = None
        self.tables[well_table_name].loc[mask, "WEFF"] = (
            WEFF[n_groups:].T.flatten().astype(np.float32)
        )
        self.tables[well_table_name].loc[mask2, "WEFF"] = WEFF_init

        self.tables[well_table_name]["WEFF"] = self.tables[well_table_name][
            "WEFF"
        ].astype(np.float32)
        self.tables[group_table_name]["GEFF"] = self.tables[group_table_name][
            "GEFF"
        ].astype(np.float32)

    @error_catcher
    def _calculate_wgeff(
        self,
        group_table_name: str,
        edge_table_name: str,
        well_table_name: str,
    ) -> None:
        """Calculates WEFF*(GEFF1*GEFF2*...*GEFFk) for each perforation"""

        for table_name, req_cols in [
            (group_table_name, ["group_id", "dt", "GEFF"]),
            (edge_table_name, ["parent_id", "child_id"]),
            (well_table_name, ["well_id", "WEFF"]),
        ]:
            cols = [k for k in req_cols if k not in self.tables[table_name]]
            if cols:
                msg = f"Some of the required columns are missing for table {table_name}: {cols}"
                logger.error(msg)
                raise RuntimeError(msg)

        ### Get all nodes and edges (for groups & wells)
        edges = (
            self.tables[edge_table_name][["parent_id", "child_id"]]
            .drop_duplicates()
            .values.tolist()
        )
        nodes = (
            self.tables[group_table_name]["group_id"].unique().tolist()
            + self.tables[well_table_name]["well_id"].unique().tolist()
        )
        n_groups = self.tables[group_table_name]["group_id"].nunique()

        WGEFF = np.vstack(
            [
                self.tables[group_table_name]
                .pivot(index="group_id", columns="dt", values="GEFF")
                .values,
                self.tables[well_table_name]
                .pivot(index="well_id", columns="dt", values="WEFF")
                .values,
            ]
        )

        G: nx.DiGraph = nx.from_edgelist(edgelist=edges, create_using=nx.DiGraph)

        matrix = get_parents_connectivity_matrix(G, nodes_order=nodes)

        self.tables[well_table_name]["WGEFF"] = (
            np.exp(matrix @ np.log(WGEFF))[n_groups:].T.flatten().astype(np.float32)
        )

    @error_catcher
    def _rename(self, table_name: str, columns: Dict[str, str]) -> None:
        """Renames columns in the dataframe"""
        self.tables[table_name].rename(columns=columns, inplace=True)

    @error_catcher
    def _fillna_with_value(
        self, table_name: str, col_to_value: Union[Dict[str, Any], Any]
    ) -> None:
        """FIlls in gaps in columns in the dataframe with specified values"""
        if isinstance(self.tables[table_name], pd.DataFrame):
            if isinstance(col_to_value, dict):
                cols = [k for k in col_to_value if k not in self.tables[table_name]]
                if cols:
                    msg = f"Some of the columns in col_to_value are missing: {cols}"
                    logger.error(msg)
                    raise RuntimeError(msg)

            self.tables[table_name].fillna(col_to_value, inplace=True)
        elif isinstance(self.tables[table_name], BlockData):
            if isinstance(col_to_value, dict):
                cols = [
                    k for k in col_to_value if k not in self.tables[table_name].features
                ]
                if cols:
                    msg = f"Some of the columns in col_to_value are missing: {cols}"
                    logger.error(msg)
                    raise RuntimeError(msg)
                for k, v in col_to_value.items():
                    idx = self.tables[table_name].features.index(k)
                    col = self.tables[table_name].values[:, idx]
                    col[np.isnan(col)] = v
            else:
                self.tables[table_name].values[
                    np.isnan(self.tables[table_name].values)
                ] = col_to_value

    @error_catcher
    def _merge(
        self,
        left_table_name: str,
        right_table_name: str,
        left_on: List[str],
        right_on: List[str],
        how: str,
        right_columns: Optional[List[str]] = None,
        common_columns: str = "keep_left",  # "keep_left", "keep_right", "keep_both"
        suffix_left: str = "_left",
        suffix_right: str = "_right",
    ) -> None:
        """Performs a merging operation."""

        # -------------------------------------------------------------------------
        # Validate common_columns option
        # -------------------------------------------------------------------------
        valid_common_columns_options = {"keep_left", "keep_right", "keep_both"}
        if common_columns not in valid_common_columns_options:
            msg = (
                f"Invalid value for common_columns: '{common_columns}'. "
                f"Must be one of {valid_common_columns_options}."
            )
            logger.error(msg)
            raise ValueError(msg)

        # -------------------------------------------------------------------------
        # Validate left table type
        # -------------------------------------------------------------------------
        if not isinstance(self.tables[left_table_name], pd.DataFrame):
            msg = (
                f"Left table must be a pd.DataFrame, "
                f"got {type(self.tables[left_table_name])}"
            )
            logger.error(msg)
            raise TypeError(msg)

        # -------------------------------------------------------------------------
        # Validate right table type
        # -------------------------------------------------------------------------
        if not isinstance(self.tables[right_table_name], (pd.DataFrame, BlockData)):
            msg = (
                f"Right table must be a pd.DataFrame or BlockData, "
                f"got {type(self.tables[right_table_name])}"
            )
            logger.error(msg)
            raise TypeError(msg)

        # -------------------------------------------------------------------------
        # Validate right_columns vs right_on overlap
        # -------------------------------------------------------------------------
        if right_columns:
            cols = list(set(right_columns) & set(right_on))
            if cols:
                msg = (
                    f"right_columns and right_on must not have the same columns: {cols}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

        # -------------------------------------------------------------------------
        # Validate left_on columns exist in left table
        # -------------------------------------------------------------------------
        cols = [k for k in left_on if k not in self.tables[left_table_name]]
        if cols:
            msg = (
                f"Some of the columns in left_on do not exist in the left table: {cols}"
            )
            logger.error(msg)
            raise RuntimeError(msg)

        # =========================================================================
        # Case 1: Right table is a pd.DataFrame
        # =========================================================================
        if isinstance(self.tables[right_table_name], pd.DataFrame):

            # Validate right_on columns exist in right table
            cols = [k for k in right_on if k not in self.tables[right_table_name]]
            if cols:
                msg = f"Some of the columns in right_on do not exist in the right table: {cols}"
                logger.error(msg)
                raise RuntimeError(msg)

            # Determine which right columns to bring (excluding join keys)
            right_cols = (
                right_columns
                if right_columns
                else list(set(self.tables[right_table_name].columns) - set(right_on))
            )

            # Validate requested right_columns exist in the right table
            cols = [k for k in right_cols if k not in self.tables[right_table_name]]
            if cols:
                msg = (
                    f"Some of the columns in right_columns do not exist "
                    f"in the right table: {cols}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

            df = self.tables[right_table_name].reset_index(drop=True)

            # ---------------------------------------------------------------------
            # Identify common columns (excluding join keys, which are handled by pandas)
            # ---------------------------------------------------------------------
            common_cols = list(
                set(self.tables[left_table_name].columns) & set(right_cols)
            )

            if common_cols:
                if common_columns == "keep_left":
                    # Original behavior: drop common columns from the right table
                    msg = (
                        f"{self._prefix()}Found common columns, which will be removed "
                        f"from the right table (keep_left): {common_cols}"
                    )
                    logger.warning(msg)
                    df.drop(columns=common_cols, inplace=True)
                    right_cols = list(set(right_cols) - set(common_cols))

                    # Standard merge (no suffixes needed)
                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df[right_cols + right_on],
                        left_on=left_on,
                        right_on=right_on,
                        how=how,
                    )

                elif common_columns == "keep_right":
                    # Drop common columns from the LEFT table, then merge
                    msg = (
                        f"{self._prefix()}Found common columns, which will be removed "
                        f"from the left table (keep_right): {common_cols}"
                    )
                    logger.warning(msg)
                    self.tables[left_table_name].drop(columns=common_cols, inplace=True)

                    # Standard merge (no suffixes needed, left no longer has those cols)
                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df[right_cols + right_on],
                        left_on=left_on,
                        right_on=right_on,
                        how=how,
                    )

                elif common_columns == "keep_both":
                    # Keep both copies, disambiguate with suffixes
                    msg = (
                        f"{self._prefix()}Found common columns, both will be kept with "
                        f"suffixes '{suffix_left}' / '{suffix_right}' (keep_both): {common_cols}"
                    )
                    logger.warning(msg)

                    # Let pandas handle suffixes via its own suffixes= parameter
                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df[right_cols + right_on],
                        left_on=left_on,
                        right_on=right_on,
                        how=how,
                        suffixes=(suffix_left, suffix_right),
                    )

            else:
                # No common columns: straightforward merge
                self.tables[left_table_name] = self.tables[left_table_name].merge(
                    df[right_cols + right_on],
                    left_on=left_on,
                    right_on=right_on,
                    how=how,
                )

            # ---------------------------------------------------------------------
            # Adjust dtypes to match the original right table's dtypes
            # ---------------------------------------------------------------------
            for col in df.columns.tolist():
                if col in self.tables[left_table_name].columns:
                    self.tables[left_table_name][col] = self.tables[left_table_name][
                        col
                    ].astype(df[col].dtype)
                else:
                    # Column may have been renamed with a suffix; try suffixed names
                    for suffix in (suffix_left, suffix_right):
                        suffixed_col = f"{col}{suffix}"
                        if suffixed_col in self.tables[left_table_name].columns:
                            self.tables[left_table_name][suffixed_col] = self.tables[
                                left_table_name
                            ][suffixed_col].astype(df[col].dtype)

            del df
            gc.collect()

        # =========================================================================
        # Case 2: Right table is a BlockData
        # =========================================================================
        elif isinstance(self.tables[right_table_name], BlockData):

            # Check if blocks coordinates file exists
            path = self._get_save_path("ResultsParsingComponent") / "blocks_coords.pkl"
            if not path.exists():
                msg = (
                    f"Can not add block data since `blocks_coords.pkl` file "
                    f"does not exist: {path}"
                )
                logger.error(msg)
                raise FileNotFoundError(msg)

            # Check if I, J, K columns exist in the left table
            cols = [k for k in ["I", "J", "K"] if k not in self.tables[left_table_name]]
            if cols:
                msg = f"Found required columns that do not exist in the left table: {cols}"
                logger.error(msg)
                raise ValueError(msg)

            # Extract perforation coordinates
            perf_coords = (
                self.tables[left_table_name][["I", "J", "K"]]
                .drop_duplicates()
                .values.astype("uint16")
            )

            # Process blocks coordinates
            mapper = {tuple(c): i for i, c in enumerate(read_pkl(path))}

            # Filter block data to keep only values for perforations
            indexes = np.array([mapper[tuple(c)] for c in perf_coords])
            self.tables[right_table_name].values = self.tables[right_table_name].values[
                :, :, indexes
            ]

            # Build a DataFrame from BlockData
            columns = []
            for m in self.tables[right_table_name].features:
                d = pd.DataFrame(
                    data=perf_coords,
                    columns=["I", "J", "K"],
                    dtype=pd.UInt16Dtype(),
                )
                d["feature"] = m
                columns.append(d)
            columns = pd.concat(columns).set_index(["I", "J", "K", "feature"]).index

            df = (
                pd.DataFrame(
                    index=pd.Index(self.tables[right_table_name].timestamps, name="dt"),
                    data=self.tables[right_table_name].values.reshape(
                        (
                            self.tables[right_table_name].values.shape[0],
                            self.tables[right_table_name].values.shape[1]
                            * len(indexes),
                        )
                    ),
                    columns=columns,
                )
                .stack(["I", "J", "K"])
                .reset_index()
            )

            # ---------------------------------------------------------------------
            # Handle common columns for BlockData path
            # ---------------------------------------------------------------------
            block_right_cols = list(set(df.columns) - set(right_on))
            common_cols = list(
                set(self.tables[left_table_name].columns) & set(block_right_cols)
            )

            if common_cols:
                if common_columns == "keep_left":
                    msg = (
                        f"{self._prefix()}Found common columns (BlockData), which will be "
                        f"removed from the right table (keep_left): {common_cols}"
                    )
                    logger.warning(msg)
                    df.drop(columns=common_cols, inplace=True)

                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df, left_on=left_on, right_on=right_on, how=how
                    )

                elif common_columns == "keep_right":
                    msg = (
                        f"{self._prefix()}Found common columns (BlockData), which will be "
                        f"removed from the left table (keep_right): {common_cols}"
                    )
                    logger.warning(msg)
                    self.tables[left_table_name].drop(columns=common_cols, inplace=True)

                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df, left_on=left_on, right_on=right_on, how=how
                    )

                elif common_columns == "keep_both":
                    msg = (
                        f"{self._prefix()}Found common columns (BlockData), both will be "
                        f"kept with suffixes '{suffix_left}' / '{suffix_right}' "
                        f"(keep_both): {common_cols}"
                    )
                    logger.warning(msg)

                    self.tables[left_table_name] = self.tables[left_table_name].merge(
                        df,
                        left_on=left_on,
                        right_on=right_on,
                        how=how,
                        suffixes=(suffix_left, suffix_right),
                    )
            else:
                # No common columns
                self.tables[left_table_name] = self.tables[left_table_name].merge(
                    df, left_on=left_on, right_on=right_on, how=how
                )

            del df
            gc.collect()

    ###################################################################################
    # I/O functions

    @error_catcher
    def _read_data_source(
        self,
        table_name: str,
        alias: str,
        origin: Literal["DATA", "RESULTS", "PREPROCESSED"],
        mnemonics: Optional[List[str]],
    ) -> None:
        """Reads a single data source"""

        if not hasattr(self, "tables"):
            self.tables = {}

        suffix = (
            ".pkl" if any(k in table_name for k in ["block", "graph"]) else ".parquet"
        )
        if origin == "PREPROCESSED":
            source_path = (
                self._get_save_path("PreprocessingComponent")
                / self._scenario
                / f"{table_name}{suffix}"
            )
            history_path = None
        else:
            source_path = (
                self._get_save_path("ResultsParsingComponent")
                / self._scenario
                / origin
                / f"{table_name}{suffix}"
            )
            history_path = None
            if origin == "RESULTS":
                history_path = (
                    self._get_save_path("ResultsParsingComponent")
                    / "HISTORY"
                    / origin
                    / f"{table_name}{suffix}"
                )

        if (history_path is not None) and (not history_path.exists()):
            msg = f"History source does not exist: {history_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if not source_path.exists():
            msg = f"Source does not exist: {source_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if suffix == ".parquet":

            self.tables[alias] = pd.read_parquet(source_path)
            if (history_path is not None) and (
                self.config.start_timestamp < self.tables[alias]["dt"].min()
            ):

                hist_df = pd.read_parquet(history_path)
                hist_df = hist_df[hist_df["dt"] < hist_df["dt"].max()]
                hist_df = hist_df[hist_df["dt"] < self.tables[alias]["dt"].min()]

                id_cols = MERGING_COLS_PIPELINE1[table_name]

                df = pd.DataFrame(
                    index=pd.DataFrame(
                        index=pd.Index(hist_df["dt"].unique(), name="dt"),
                        columns=self.tables[alias][id_cols]
                        .drop_duplicates()
                        .set_index(id_cols)
                        .index,
                    )
                    .stack()
                    .index
                )

                self.tables[alias].set_index(["dt"] + id_cols, inplace=True)

                self.tables[alias] = pd.concat(
                    [df, self.tables[alias]],
                    axis=0,
                )

                hist_df.set_index(["dt"] + id_cols, inplace=True)

                self.tables[alias].loc[hist_df.index, hist_df.columns] = hist_df.values

                del hist_df, df
                gc.collect()

                self.tables[alias].reset_index(inplace=True)

            if mnemonics is not None:
                cols = [k for k in mnemonics if k not in self.tables[alias].columns]
                if cols:
                    msg = f"Found {len(cols)} mnemonics that does not exist in the source data: {cols}"
                    logger.error(msg)
                    raise ValueError(msg)

                id_cols = [k for k in self.tables[alias].columns if k in IDENTIFIERS]
                cols = [k for k in mnemonics if k in id_cols]
                if cols:
                    msg = f"Mnemonics can not include ID columns: {cols}"
                    logger.error(msg)
                    raise ValueError(msg)

                self.tables[alias] = self.tables[alias][id_cols + mnemonics]

        else:

            self.tables[alias] = read_pkl(source_path)

            if (history_path is not None) and (
                self.config.start_timestamp < self.tables[alias].timestamps[0]
            ):

                hist_data = read_pkl(history_path)

                if self.tables[alias].features != hist_data.features:
                    msg = (
                        f"Can not read source data since the mismatch in features between history and forecast. "
                        f"History: {hist_data.features}. Forecast: {self.tables[alias].features}"
                    )
                    logger.error(msg)
                    raise RuntimeError(msg)

                min_ts = min(self.tables[alias].timestamps)
                indices = [
                    i for i, k in enumerate(hist_data.timestamps[:-1]) if k < min_ts
                ]

                self.tables[alias].values = np.vstack(
                    [hist_data.values[indices], self.tables[alias].values]
                )
                self.tables[alias].timestamps = [
                    hist_data.timestamps[i] for i in indices
                ] + self.tables[alias].timestamps

                del hist_data
                gc.collect()

            if mnemonics is not None:
                cols = [k for k in mnemonics if k not in self.tables[alias].features]
                if cols:
                    msg = f"Found {len(cols)} mnemonics that does not exist in the source data: {cols}"
                    logger.error(msg)
                    raise ValueError(msg)

                self.tables[alias].values = self.tables[alias].values[
                    :, [self.tables[alias].features.index(k) for k in mnemonics], :
                ]
                self.tables[alias].features = mnemonics

    @error_catcher
    def _save_table(self, table_name: str, filename: Optional[str] = None) -> None:
        """Saves the table"""

        output_dir: Path = self._get_save_path() / self._scenario
        output_dir.mkdir(exist_ok=True, parents=False)

        filename_ = filename if filename is not None else table_name

        if isinstance(self.tables[table_name], pd.DataFrame):
            check_missing(df=self.tables[table_name], prefix="", level="warn")
            self.tables[table_name].to_parquet(
                output_dir / f"{filename_}.parquet", index=False
            )
        else:
            save_pkl(
                path=output_dir / f"{filename_}.pkl",
                data=self.tables[table_name],
            )

    ###################################################################################
    # Auxiliarly after processing functions

    @error_catcher
    def _get_new_timestamps(
        self,
        table_name: str,
        timetamps_orig: List[datetime],
        timestamps_to_keep: Union[Dict[str, Any], List[datetime]],
    ) -> List[datetime]:
        """
        Determines timestamps specified via `timestamps_to_keep` that are
        new to the data.

        Args:
            table_name (str):
                Name of the table to be processed.
            timetamps_orig (str):
                Original timestamps.
            timestamps_to_keep (Union[Dict[str, Any], List[datetime]]):
                Tiemstamps to keep

        Returns:
            List[datetime]:
                New timestamps
        """

        if not hasattr(self, "_timestamps"):
            self._timestamps = {}

        if isinstance(timestamps_to_keep, list):
            self._timestamps[table_name] = timestamps_to_keep.copy()
        elif isinstance(timestamps_to_keep, dict):
            self._timestamps[table_name] = pd.date_range(**timestamps_to_keep).tolist()

        min_ts, max_ts = min(self._timestamps[table_name]), max(
            self._timestamps[table_name]
        )
        min_ts_orig, max_ts_orig = min(timetamps_orig), max(timetamps_orig)

        if min_ts < min_ts_orig:
            msg = (
                "Min timestamp in `timestamps_to_keep` is less than min timestamp in the data: "
                f"{min_ts} < {min_ts_orig}"
            )
            logger.error(msg)
            raise ValueError(msg)

        if max_ts > max_ts_orig:
            msg = (
                "Max timestamp in `timestamps_to_keep` is more than max timestamp in the data: "
                f"{max_ts} > {max_ts_orig}"
            )
            logger.error(msg)
            raise ValueError(msg)

        new_timestamps = list(set(self._timestamps[table_name]) - set(timetamps_orig))
        return new_timestamps

    @error_catcher
    def _reset_cache(self, full: bool = True) -> None:
        """Clears cache after all modification for a table"""
        self._timestamps = {}
        self.tables = {}
        self._func_pos = None
        self._pipeline = None
        if full:
            self._scenario = None
        gc.collect()

    ###################################################################################
    # Main functions

    def _execute(self) -> None:

        self._reset_cache(True)

        for scenario in self.config.scenarios:
            logger.info(f"----------> Processing scenario: {scenario}")

            with TempClassAttribute(self, "_scenario", scenario):

                for pipeline_name, cfgs in self.config.pipelines.items():

                    if cfgs.skip:
                        logger.info(
                            f"----- Skipping Processing pipeline: {pipeline_name}"
                        )
                        continue

                    logger.info(f"-----> Processing pipeline: {pipeline_name}")
                    with TempClassAttribute(self, "_pipeline", pipeline_name):
                        for i, cfg in enumerate(cfgs.processors):
                            logger.info(
                                f"Applying processing function {i}: {cfg.method}"
                            )
                            with TempClassAttribute(self, "_func_pos", i):
                                getattr(self, cfg.method)(**cfg.kwargs)
                        self._reset_cache(False)
                    logger.info(f"<----- Finished pipeline: {pipeline_name}")

            logger.info(f"<---------- Processed scenario: {scenario}")
