"""Data structure for pipeline1 data."""

from datetime import datetime
from pathlib import Path
from typing import *

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..logger import logger
from ..utils.common import read_pkl, read_yaml
from ..utils.math import get_merger, group_indices
from .block import BlockData
from .udq import UDQData
from .vfp import VFPData
from .context import ContextContent

#############################################################################
### Pipeline 1 related data structures

#####################################
### Base classes


class BasePrimaryMetadata(BaseModel):
    """
    Base class for all level primary metadata dataclasses.

    Attributes:
        dt (List[datetime]):
            List of timestamps of shape (n_timestamps,).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dt: Annotated[List[datetime], ("n_timestamps")]


class BaseMetadata(BaseModel):
    """
    Base class for all level metadata dataclasses.

    Subclasses are expected to define a ``primary`` field (a subclass of
    :class:`BasePrimaryMetadata`) and an ``extra`` field holding additional
    per-entity metadata arrays.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)


class BaseDataset(BaseModel):
    """
    Base class for all level data dataclasses.

    Subclasses are expected to define a ``metadata`` field (a subclass of
    :class:`BaseMetadata`) and a ``features`` field mapping feature names
    to 2D arrays of shape (n_entities, n_timestamps).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)


class DataSchema(BaseModel):
    """
    Schema definition for a single entity level (e.g. block, well, group).

    Specifies which columns should be treated as extra metadata and which
    as model features. Validates that there is no overlap between the two
    groups.

    Attributes:
        extra_metadata_features (Optional[List[str]]):
            Column names to be loaded as extra (non-primary) metadata.
            Defaults to None (no extra metadata columns).
        features (Optional[List[str]]):
            Column names to be loaded as model features.
            Defaults to None, in which case all columns that are not primary
            or extra metadata are used.

    Raises:
        RuntimeError:
            If any column name appears in both ``extra_metadata_features``
            and ``features``.
    """

    extra_metadata_features: Optional[List[str]] = None
    features: Optional[List[List[str]]] = None

    @model_validator(mode="after")
    def validate(self) -> "DataSchema":
        """
        Validate that ``extra_metadata_features`` and ``features`` are disjoint.

        Returns:
            DataSchema:
                The validated instance (unchanged if either field is None).

        Raises:
            RuntimeError:
                If one or more column names appear in both
                ``extra_metadata_features`` and ``features``.
        """

        if self.features is not None:
            features_flatten = [k for v in self.features for k in v]
            if len(set(features_flatten)) != len(features_flatten):
                msg = f"`features` must be unique, found duplicates"
                logger.error(msg)
                raise RuntimeError(msg)

        if self.extra_metadata_features is not None:
            if len(set(self.extra_metadata_features)) != len(
                self.extra_metadata_features
            ):
                msg = f"`extra_metadata_features` must be unique, found duplicates"
                logger.error(msg)
                raise RuntimeError(msg)

        if (self.features is not None) and (self.extra_metadata_features is not None):
            common = list(set(features_flatten) & set(self.extra_metadata_features))
            if common:
                msg = (
                    f"Found {len(common)} common features between "
                    f"`extra_metadata_features` and `features`: {common}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

        return self


class DatasetSchema(BaseModel):
    """
    Schema definition for all entity levels in a dataset.

    Aggregates individual :class:`DataSchema` objects for each supported
    entity level. Each field defaults to an empty :class:`DataSchema`,
    meaning all non-primary columns will be treated as features and no
    extra metadata columns are declared.

    Attributes:
        block (DataSchema):
            Schema for block-level data. Defaults to ``DataSchema()``.
        perforation (DataSchema):
            Schema for perforation-level data. Defaults to ``DataSchema()``.
        well (DataSchema):
            Schema for well-level data. Defaults to ``DataSchema()``.
        group (DataSchema):
            Schema for group-level data. Defaults to ``DataSchema()``.
        edge (DataSchema):
            Schema for edge-level data. Defaults to ``DataSchema()``.
    """

    block: DataSchema = DataSchema()
    perforation: DataSchema = DataSchema()
    well: DataSchema = DataSchema()
    group: DataSchema = DataSchema()
    edge: DataSchema = DataSchema()


#####################################
### Edge level data


class EdgePrimaryMetadata(BasePrimaryMetadata):
    """
    Edge level primary metadata.

    Attributes:
        dt (List[datetime]):
            Inherited. List of timestamps of shape (n_timestamps,).
        child_id (NDArray[np.str_]):
            Array of child node identifiers of shape (n_edges,).
        parent_id (NDArray[np.str_]):
            Array of parent node identifiers of shape (n_edges,).
    """

    child_id: Annotated[NDArray[np.str_], ("n_edges")]
    parent_id: Annotated[NDArray[np.str_], ("n_edges")]


class EdgeMetadata(BaseMetadata):
    """
    Edge level metadata.

    Attributes:
        primary (EdgePrimaryMetadata):
            Primary metadata containing timestamps, child IDs, and parent IDs.
        extra (Dict[str, NDArray]):
            Dictionary of additional edge-level metadata arrays,
            each of shape (n_edges,).
        group_to_scenarios_mask (NDArray):
            For each edge masks scenarios in which it exists
    """

    primary: EdgePrimaryMetadata
    extra: Dict[str, Annotated[NDArray, ("n_edges")]]
    group_to_scenarios_mask: Annotated[NDArray, ("n_edges", "n_scenarios")]


class EdgeDataset(BaseDataset):
    """
    Edge level data.

    Attributes:
        metadata (EdgeMetadata):
            Metadata for all edges.
        features (List[NDArray]):
            List containing features as 4D arrays in
            different groups.
        features_idx (Dict[str, Tuple[int, int]]):
            Maps a feature name to indices with which
            you can access its values in the 'features'
        features_names (List[List[str]]):
            Names of the features per group.
    """

    metadata: EdgeMetadata
    features: List[
        Annotated[NDArray, ("n_edges", "n_timestamps", "n_scenarios", "n_features")]
    ]
    features_idx: Dict[str, Tuple[int, int]]
    features_names: List[List[str]]


#####################################
### Group level data


class GroupPrimaryMetadata(BasePrimaryMetadata):
    """
    Group level primary metadata.

    Attributes:
        dt (List[datetime]):
            Inherited. List of timestamps of shape (n_timestamps,).
        group_id (NDArray[np.str_]):
            Array of group identifiers of shape (n_groups,).
    """

    group_id: Annotated[NDArray[np.str_], ("n_groups")]


class GroupMetadata(BaseMetadata):
    """
    Group level metadata.

    Attributes:
        primary (GroupPrimaryMetadata):
            Primary metadata containing timestamps and group IDs.
        extra (Dict[str, NDArray]):
            Dictionary of additional group-level metadata arrays,
            each of shape (n_groups,).
        group_to_scenarios_mask (NDArray):
            For each group masks scenarios in which it exists
    """

    primary: GroupPrimaryMetadata
    extra: Dict[str, Annotated[NDArray, ("n_groups")]]
    group_to_scenarios_mask: Annotated[NDArray, ("n_groups", "n_scenarios")]


class GroupDataset(BaseDataset):
    """
    Group level data.

    Attributes:
        metadata (GroupMetadata):
            Metadata for all groups.
        features (List[NDArray]):
            List containing features as 4D arrays in
            different groups.
        features_idx (Dict[str, Tuple[int, int]]):
            Maps a feature name to indices with which
            you can access its values in the 'features'
        features_names (List[List[str]]):
            Names of the features per group.
    """

    metadata: GroupMetadata
    features: List[
        Annotated[NDArray, ("n_groups", "n_timestamps", "n_scenarios", "n_features")]
    ]
    features_idx: Dict[str, Tuple[int, int]]
    features_names: List[List[str]]


#####################################
### Well level data


class WellPrimaryMetadata(BasePrimaryMetadata):
    """
    Well level primary metadata.

    Attributes:
        dt (List[datetime]):
            Inherited. List of timestamps of shape (n_timestamps,).
        well_id (NDArray[np.str_]):
            Array of well identifiers of shape (n_wells,).
    """

    well_id: Annotated[NDArray[np.str_], ("n_wells")]


class WellMetadata(BaseMetadata):
    """
    Well level metadata.

    Attributes:
        primary (WellPrimaryMetadata):
            Primary metadata containing timestamps and well IDs.
        extra (Dict[str, NDArray]):
            Dictionary of additional well-level metadata arrays,
            each of shape (n_wells,).
        group_to_scenarios_mask (NDArray):
            For each well masks scenarios in which it exists
    """

    primary: WellPrimaryMetadata
    extra: Dict[str, Annotated[NDArray, ("n_wells")]]
    group_to_scenarios_mask: Annotated[NDArray, ("n_wells", "n_scenarios")]


class WellDataset(BaseDataset):
    """
    Well level data.

    Attributes:
        metadata (WellMetadata):
            Metadata for all wells.
        features (List[NDArray]):
            List containing features as 4D arrays in
            different groups.
        features_idx (Dict[str, Tuple[int, int]]):
            Maps a feature name to indices with which
            you can access its values in the 'features'
        features_names (List[List[str]]):
            Names of the features per group.
    """

    metadata: WellMetadata
    features: List[
        Annotated[NDArray, ("n_wells", "n_timestamps", "n_scenarios", "n_features")]
    ]
    features_idx: Dict[str, Tuple[int, int]]
    features_names: List[List[str]]


#####################################
### Perforation level data


class PerforationPrimaryMetadata(BasePrimaryMetadata):
    """
    Perforation level primary metadata.

    Attributes:
        dt (List[datetime]):
            Inherited. List of timestamps of shape (n_timestamps,).
        well_IJK (NDArray[np.str_]):
            Array of well IJK identifiers (e.g. ``"WELL_1_2_3"``)
            of shape (n_perforations,).
    """

    well_IJK: Annotated[NDArray[np.str_], ("n_perforations")]


class PerforationMetadata(BaseMetadata):
    """
    Perforation level metadata.

    Attributes:
        primary (PerforationPrimaryMetadata):
            Primary metadata containing timestamps and well IJK identifiers.
        extra (Dict[str, NDArray]):
            Dictionary of additional perforation-level metadata arrays,
            each of shape (n_perforations,). Common keys include
            ``"I"``, ``"J"``, ``"K"`` (grid coordinates) and
            ``"well_id"`` (parent well identifier).
        group_to_scenarios_mask (NDArray):
            For each perforation masks scenarios in which it exists
    """

    primary: PerforationPrimaryMetadata
    extra: Dict[str, Annotated[NDArray, ("n_perforations")]]
    group_to_scenarios_mask: Annotated[NDArray, ("n_perforations", "n_scenarios")]


class PerforationDataset(BaseDataset):
    """
    Perforation level data.

    Attributes:
        metadata (PerforationMetadata):
            Metadata for all perforations.
        features (List[NDArray]):
            List containing features as 4D arrays in
            different groups.
        features_idx (Dict[str, Tuple[int, int]]):
            Maps a feature name to indices with which
            you can access its values in the 'features'
        features_names (List[List[str]]):
            Names of the features per group.
    """

    metadata: PerforationMetadata
    features: List[
        Annotated[
            NDArray, ("n_perforations", "n_timestamps", "n_scenarios", "n_features")
        ]
    ]
    features_idx: Dict[str, Tuple[int, int]]
    features_names: List[List[str]]


#####################################
### Block level data


class BlockPrimaryMetadata(BasePrimaryMetadata):
    """
    Block level primary metadata.

    Attributes:
        dt (List[datetime]):
            Inherited. List of timestamps of shape (n_timestamps,).
        IJK (List[Tuple[int, int, int]]):
            Array of (I, J, K) grid coordinates of shape (n_blocks, 3).
    """

    IJK: List[Tuple[int, int, int]]


class BlockMetadata(BaseMetadata):
    """
    Block level metadata.

    Attributes:
        primary (BlockPrimaryMetadata):
            Primary metadata containing timestamps and block coordinates.
        extra (Dict[str, NDArray]):
            Dictionary of additional block-level metadata arrays,
            each of shape (n_blocks,).
        group_to_scenarios_mask (NDArray):
            For each block masks scenarios in which it exists
    """

    primary: BlockPrimaryMetadata
    extra: Dict[str, Annotated[NDArray, ("n_blocks")]]
    group_to_scenarios_mask: Annotated[NDArray, ("n_blocks", "n_scenarios")]


class BlockDataset(BaseDataset):
    """
    Block level data.

    Attributes:
        metadata (BlockMetadata):
            Metadata for all blocks.
        features (List[NDArray]):
            List containing features as 4D arrays in
            different groups.
        features_idx (Dict[str, Tuple[int, int]]):
            Maps a feature name to indices with which
            you can access its values in the 'features'
        features_names (List[List[str]]):
            Names of the features per group.
    """

    metadata: BlockMetadata
    features: List[
        Annotated[NDArray, ("n_blocks", "n_timestamps", "n_scenarios", "n_features")]
    ]
    features_idx: Dict[str, Tuple[int, int]]
    features_names: List[List[str]]


#####################################
### All levels data


class PathSchema(BaseModel):
    """
    Schema describing where a single data source file is located.

    Attributes:
        origin (Literal["DATA", "RESULTS", "PREPROCESSED"]):
            Sub-directory origin of the file within the scenario directory.
            - ``"PREPROCESSED"``: file lives under ``<data_dir>/preprocessed/<scenario_id>/``.
            - ``"DATA"`` or ``"RESULTS"``: file lives under ``<data_dir>/parsed/<scenario_id>/<origin>/``.
        filename (str):
            Name of the file (including extension) within the origin directory.
    """

    origin: Literal["DATA", "RESULTS", "PREPROCESSED"]
    filename: str

    def get_path(self, data_dir: Path, scenario_id: str) -> Path:
        """
        Resolve and return the full path to the data file.

        Args:
            data_dir (Path):
                Root data directory containing ``preprocessed/`` and ``parsed/``
                sub-directories.
            scenario_id (str):
                Identifier of the scenario (used as a sub-directory name).

        Returns:
            Path:
                Absolute path to the file.

        Raises:
            FileNotFoundError:
                If the resolved path does not exist on disk.
        """
        if self.origin == "PREPROCESSED":
            path = data_dir / "preprocessed" / scenario_id / self.filename
        else:
            path = data_dir / "parsed" / scenario_id / self.origin / self.filename

        if not path.exists():
            msg = f"Resulting path does not exist: {path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        return path


class PathConfig(BaseModel):
    """
    Configuration mapping each data source to its file location.

    Attributes:
        data_dir (Path):
            Root directory that contains the ``preprocessed/`` and
            ``parsed/`` sub-directories.
        sources_path_config (Dict[str, PathSchema]):
            Mapping from source name to its :class:`PathSchema`.
            Supported keys: ``"block"``, ``"perforation"``, ``"well"``,
            ``"group"``, ``"edge"``, ``"graph"``, ``"vfp"``, ``"udq"``.

    Raises:
        FileNotFoundError:
            If ``data_dir`` does not exist on disk.
    """

    data_dir: Path
    sources_path_config: Dict[
        Literal[
            "block",
            "perforation",
            "well",
            "group",
            "edge",
            "graph",
            "vfp",
            "udq",
        ],
        PathSchema,
    ]

    @model_validator(mode="after")
    def validate(self) -> "PathConfig":
        """
        Validate that ``data_dir`` exists on disk.

        Returns:
            PathConfig:
                The validated instance (unchanged).

        Raises:
            FileNotFoundError:
                If ``data_dir`` does not exist.
        """
        if not self.data_dir.exists():
            msg = f"data_dir does not exist: {self.data_dir}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        return self


class Dataset(BaseModel):
    """
    Top-level container holding data for all entity levels in a scenario.

    Stores optional datasets for each entity level (block, perforation, well,
    group, edge) along with supplementary objects (graph topology, VFP tables,
    UDQ data). After initialisation, merger callables are automatically built
    for every pair of levels that share a known parent–child relationship.

    Attributes:
        block (Optional[BlockDataset]):
            Block-level data. Defaults to None.
        perforation (Optional[PerforationDataset]):
            Perforation-level data. Defaults to None.
        well (Optional[WellDataset]):
            Well-level data. Defaults to None.
        group (Optional[GroupDataset]):
            Group-level data. Defaults to None.
        edge (Optional[EdgeDataset]):
            Edge-level data. Defaults to None.
        graph (Optional[nx.DiGraph]):
            Directed graph representing the network topology. Defaults to None.
        vfp (Optional[VFPData]):
            VFP table data. Defaults to None.
        udq (Optional[UDQData]):
            User-defined queries data. Defaults to None.
        mergers (Dict[Tuple[str, str], Callable]):
            Mapping from a ``(source_level, target_level)`` pair to a callable
            that maps indices from one level to another. Populated automatically
            by :meth:`_add_mergers` during ``__init__``.
        persistent_data (Optional[ContextContent]):
            Persistent data from ContextContent. Defaults to None
        scenarios (List[str]):
            List of uploaded scenarios to the dataset. Defaults
            to empty list.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    path_config: PathConfig
    schema: DatasetSchema

    block: Optional[BlockDataset] = None
    perforation: Optional[PerforationDataset] = None
    well: Optional[WellDataset] = None
    group: Optional[GroupDataset] = None
    edge: Optional[EdgeDataset] = None

    graph: Optional[nx.DiGraph] = None
    vfp: Optional[VFPData] = None
    udq: Optional[UDQData] = None

    persistent_data: Optional[ContextContent] = None

    scenarios: List[str] = []

    mergers: Dict[
        Tuple[
            Literal["block", "perforation", "well", "group"],
            Literal["block", "perforation", "well", "group"],
        ],
        Callable,
    ] = {}

    ##########################################################################
    ### New data management functions

    def add_scenarios(self, scenario_ids: List[str]) -> None:
        """
        Adds data to the dataset from multiple scenarios.

        Fix: was calling self.add_scenarios() (itself) instead of
        self.add_scenario(), causing infinite recursion.
        """

        if len(set(scenario_ids)) != len(scenario_ids):
            msg = f"Scenarios must be unique, found duplicates"
            logger.error(msg)
            raise RuntimeError(msg)

        for scenario_id in scenario_ids:
            # Fix: was self.add_scenarios() — infinite recursion bug
            self.add_scenario(scenario_id)

    def add_scenario(self, scenario_id: str) -> None:
        """
        Adds data to the dataset from a single scenario.

        Fixes applied:
        - Entity ID matching now uses pd.Index.get_indexer() (vectorised)
          instead of Python-level set/zip loops.
        - group_to_scenarios_mask is grown by appending a zero column and
          setting only the matched rows, instead of allocating a full new
          array and copying the old mask into it.
        - Features are expanded in a single fused allocation that covers
          both the new-entity rows and the new scenario column, eliminating
          the previous double-concatenation per feature group.
        """

        ### Verify if it is a new scenario
        if scenario_id in self.scenarios:
            msg = f"Can not add a scenario that already exists in the dataset"
            logger.error(msg)
            raise RuntimeError(msg)

        ### Prepare scenario data
        data = self._prepare_scenario_data(scenario_id=scenario_id)

        ### Just add the scenario data if it is the first scenario
        if len(self.scenarios) == 0:
            for kw in list(data.keys()):
                setattr(self, kw, data[kw])
                del data[kw]
            self._add_persistent_data()
            self.scenarios.append(scenario_id)
            logger.info(f"Added scenario {scenario_id} (first one)")
            return

        ### Process each level separately if it is not the first scenario
        for level in data:

            if isinstance(data[level], (VFPData, UDQData)):
                msg = f"Can not merge vfp and udq data since it is not supported"
                logger.error(msg)
                raise NotImplementedError(msg)

            # Check timestamps
            if set(getattr(self, level).metadata.primary.dt) != set(
                data[level].metadata.primary.dt
            ):
                msg = (
                    f"Can not add scenario to dataset since the "
                    f"timestamps sets are different"
                )
                raise RuntimeError(msg)

            # ----------------------------------------------------------------
            # Build id arrays for the existing level and the incoming data
            # using pd.Index for fast, vectorised lookups — avoids the
            # previous Python-level zip/set loops which were O(n) per entity
            # with high constant factors.
            # ----------------------------------------------------------------
            id_cols = list(getattr(self, level).metadata.primary.__annotations__)
            id_cols = [c for c in id_cols if c != "dt"]

            def _build_index(primary_obj, cols):
                """Build a pd.Index from one or more id columns."""
                if len(cols) == 1:
                    return pd.Index(getattr(primary_obj, cols[0]))
                return pd.MultiIndex.from_arrays(
                    [getattr(primary_obj, c) for c in cols]
                )

            existing_primary = getattr(self, level).metadata.primary
            new_primary = data[level].metadata.primary

            idx_existing = _build_index(existing_primary, id_cols)
            idx_new = _build_index(new_primary, id_cols)

            # Boolean mask over the NEW entities that are not yet in the dataset
            is_brand_new = idx_existing.get_indexer(idx_new) == -1  # shape (n_new,)
            new_indices = np.where(is_brand_new)[0].astype(np.uint32)

            # Integer positions inside idx_existing where each new entity lands
            # (only for entities that are already known; -1 for brand-new ones)
            new_in_existing = idx_existing.get_indexer(idx_new)  # shape (n_new,)
            # After we append new rows, the brand-new entities will sit at the end
            n_existing = len(idx_existing)
            for offset, ni in enumerate(new_indices):
                new_in_existing[ni] = n_existing + offset

            # mask: position in the (post-expansion) existing array for every
            # entity that appears in the incoming scenario
            mask = new_in_existing.astype(np.uint32)  # shape (n_new,)

            if (level == "block") and (len(new_indices) > 0):
                msg = f"Did not expect to have different blocks in the new scenario"
                logger.error(msg)
                raise RuntimeError(msg)

            # ----------------------------------------------------------------
            # Expand primary metadata for brand-new entities (if any)
            # ----------------------------------------------------------------
            if len(new_indices) > 0:
                for k in id_cols:
                    old_vals = getattr(existing_primary, k)
                    new_vals = getattr(new_primary, k)[new_indices]
                    setattr(
                        existing_primary,
                        k,
                        np.concatenate([old_vals, new_vals]),
                    )

                # Expand extra metadata
                for k in data[level].metadata.extra:
                    getattr(self, level).metadata.extra[k] = np.concatenate(
                        [
                            getattr(self, level).metadata.extra[k],
                            data[level].metadata.extra[k][new_indices],
                        ]
                    )

            # ----------------------------------------------------------------
            # Grow group_to_scenarios_mask efficiently:
            # append a single False column on the right, then set True only
            # for the rows that appear in this scenario.  This avoids
            # allocating a full new array and bulk-copying the old mask.
            # ----------------------------------------------------------------
            old_mask = getattr(self, level).metadata.group_to_scenarios_mask
            n_total = n_existing + len(new_indices)  # rows after expansion

            # Allocate the new column (all False)
            new_col = np.zeros((n_total, 1), dtype=np.bool_)

            if len(new_indices) > 0:
                # Stack the old mask with zero rows for the brand-new entities,
                # then append the new scenario column — one allocation.
                zero_rows = np.zeros(
                    (len(new_indices), old_mask.shape[1]), dtype=np.bool_
                )
                old_mask = np.concatenate([old_mask, zero_rows], axis=0)

            # Combine horizontally: existing history + new scenario column
            new_col[mask] = True
            getattr(self, level).metadata.group_to_scenarios_mask = np.concatenate(
                [old_mask, new_col], axis=1
            )

            # ----------------------------------------------------------------
            # Fused feature expansion:
            # For each feature group we build the final (n_total, T, S+1, F)
            # array in a single allocation rather than doing two sequential
            # np.concatenate calls (one for entities, one for the scenario
            # axis) which each copied the entire growing array.
            # ----------------------------------------------------------------
            n_scenarios_old = old_mask.shape[1]

            for k in range(len(data[level].features)):
                old_feat = getattr(self, level).features[k]
                new_feat = data[level].features[k]  # shape (n_new, T, 1, F)

                _, T, _, F = old_feat.shape

                # Single allocation for the fully expanded array
                out = np.zeros(
                    (n_total, T, n_scenarios_old + 1, F), dtype=old_feat.dtype
                )

                # Copy existing data (entity rows 0..n_existing, scenarios 0..S-1)
                out[:n_existing, :, :n_scenarios_old, :] = old_feat

                # Write the incoming scenario into the last scenario slot
                # for every entity that is present in the new scenario.
                # new_feat has shape (n_new_entities, T, 1, F); squeeze the
                # scenario axis (it is always 1 for freshly prepared data).
                out[mask, :, -1, :] = new_feat[:, :, 0, :]

                getattr(self, level).features[k] = out

        # Add a new scenario to the list
        self.scenarios.append(scenario_id)

        logger.info(f"Added scenario {scenario_id}")

    def _prepare_scenario_data(self, scenario_id: str) -> Dict[str, BaseDataset]:
        """
        Prepares data from a single scenario before adding to the dataset.
        """

        if (self.path_config is None) and (self.schema is None):
            msg = (
                f"Can not prepare scenario data since 'path_config' and "
                f"'schema' are not specified"
            )
            logger.error(msg)
            raise RuntimeError(msg)

        data = {}

        for level, cfg in self.path_config.sources_path_config.items():

            if cfg is None:
                continue

            path = cfg.get_path(
                data_dir=self.path_config.data_dir, scenario_id=scenario_id
            )

            if level == "block":
                df = read_pkl(path)
                blocks_coords = read_pkl(
                    self.path_config.data_dir / "parsed/blocks_coords.pkl"
                )
                cols = df.features + ["dt", "IJK"]
            elif level in ("vfp", "udq"):
                data[level] = read_pkl(path)
                continue

            else:
                df = pd.read_parquet(path)
                cols = df.columns

            # Check if primary metadata features exist
            data_class = self.__annotations__[level].__args__[0]
            metadata_class = data_class.__annotations__["metadata"]
            primary_mc = metadata_class.__annotations__["primary"]
            primary_feats = list(primary_mc.model_fields.keys())
            missing = [k for k in primary_feats if k not in cols]
            if missing:
                msg = (
                    f"Can not initialize Dataset.{level} data since the some "
                    f"primary metadata features are missing: {missing}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

            # Check if extra metadata features exist
            extra_feats = []
            if level != "block":
                extra_feats = getattr(self.schema, level).extra_metadata_features
                extra_feats = extra_feats if extra_feats is not None else []
                missing = [k for k in extra_feats if k not in cols]
                if missing:
                    msg = (
                        f"Can not initialize Dataset.{level} data since the some "
                        f"extra metadata features are missing: {missing}"
                    )
                    logger.error(msg)
                    raise RuntimeError(msg)

            # Check if features exist
            feats = getattr(self.schema, level).features
            feats = (
                feats
                if feats is not None
                else list(
                    map(
                        lambda x: [x],
                        set(cols) - set(primary_feats) - set(extra_feats),
                    )
                )
            )
            feats_flatten = [k for v in feats for k in v]
            missing = [k for k in feats_flatten if k not in cols]
            if missing:
                msg = (
                    f"Can not initialize Dataset.{level} data since the some "
                    f"features are missing: {missing}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

            # Initialize the metadata part
            primary_feats_no_dt = [f for f in primary_feats if f != "dt"]

            if isinstance(df, pd.DataFrame):
                meta_cols = primary_feats_no_dt + extra_feats
                metadata_df = df[meta_cols].drop_duplicates(
                    subset=primary_feats_no_dt, keep="last"
                )
                metadata = metadata_class(
                    primary=primary_mc(
                        dt=df["dt"].unique().tolist(),
                        **{k: metadata_df[k].to_numpy() for k in primary_feats_no_dt},
                    ),
                    extra={k: metadata_df[k].to_numpy() for k in extra_feats},
                    group_to_scenarios_mask=np.ones(
                        (len(metadata_df), 1), dtype=np.bool_
                    ),
                )

                pivoted = df.pivot_table(
                    index=primary_feats_no_dt,
                    columns="dt",
                    values=feats_flatten,
                    aggfunc="first",
                    sort=False,
                )
                # pivoted has a MultiIndex on columns: (feature, dt)
                # Reorder columns so dt order matches metadata
                dt_order = metadata.primary.dt
                features_dict: Dict[str, NDArray] = {}
                for f in feats_flatten:
                    # shape: (n_entities, n_timestamps)
                    arr = (
                        pivoted[f]
                        .reindex(columns=dt_order)
                        .astype(str(df[f].dtype).lower())
                        .to_numpy()
                    )
                    # shape: (n_entities, n_timestamps, 1, 1)
                    features_dict[f] = arr[..., np.newaxis, np.newaxis]

            elif isinstance(df, BlockData):
                metadata = metadata_class(
                    primary=primary_mc(
                        dt=df.timestamps,
                        IJK=list(map(tuple, blocks_coords)),
                    ),
                    extra={},
                    group_to_scenarios_mask=np.ones(
                        (len(blocks_coords), 1), dtype=np.bool_
                    ),
                )
                features_dict = {
                    f: df.values[:, df.features.index(f), :].T[
                        ..., np.newaxis, np.newaxis
                    ]
                    for f in feats_flatten
                }

            else:
                msg = f"Unsupported data type was passed: {type(df)}"
                logger.error(msg)
                raise NotImplementedError(msg)

            # Concatenate feature groups — now only one concatenation per group
            # instead of one pivot + one concatenation per feature.
            features = [
                np.concatenate([features_dict[k] for k in v], axis=-1) for v in feats
            ]
            features_idx = dict(
                (k, (j, i)) for j, v in enumerate(feats) for i, k in enumerate(v)
            )

            # Initialize the level data
            data[level] = data_class(
                metadata=metadata,
                features=features,
                features_idx=features_idx,
                features_names=feats,
            )

            del df, metadata

        # Sort perforation data properly
        if "perforation" in data:
            if all(
                k in data["perforation"].metadata.extra
                for k in ["well_id", "I", "J", "K"]
            ):
                indices = (
                    pd.DataFrame.from_dict(data["perforation"].metadata.extra)[
                        ["well_id", "I", "J", "K"]
                    ]
                    .sort_values(by=["well_id", "I", "J", "K"])
                    .index.to_numpy()
                )

                for f in data["perforation"].metadata.extra:
                    data["perforation"].metadata.extra[f] = data[
                        "perforation"
                    ].metadata.extra[f][indices]

                data["perforation"].metadata.primary.well_IJK = data[
                    "perforation"
                ].metadata.primary.well_IJK[indices]

                for f in range(len(data["perforation"].features)):
                    data["perforation"].features[f] = data["perforation"].features[f][
                        indices
                    ]

        return data

    def _add_persistent_data(self):
        """Adds persistent data from ContextContent to the Dataset"""

        if (self.path_config is None) and (self.schema is None):
            msg = (
                f"Can not add persistent data since 'path_config' and "
                f"'schema' are not specified"
            )
            logger.error(msg)
            raise RuntimeError(msg)

        path = self.path_config.data_dir / "parsed" / "ContextContent.pkl"
        if not path.exists():
            logger.warning(
                f"Persistent data will not be added since ContextContent.pkl "
                f"file does not exist in data_dir: {path}"
            )
            return
        else:
            self.persistent_data = read_pkl(path)
            self.persistent_data.history.GRID = None
            self.persistent_data.forecast.GRID = (
                self.persistent_data.forecast.GRID.query("ACTNUM == 1")
            )

        # Add GRID data to BlockDataset
        if self.block is not None:
            cols = [
                k
                for k in self.schema.block.extra_metadata_features
                if k not in self.persistent_data.forecast.GRID
            ]
            if cols:
                msg = (
                    f"Some of the extra_metadata_features do not exist in "
                    f"GRID data: {cols}"
                )
                logger.error(msg)
                raise RuntimeError(msg)

            self.persistent_data.forecast.GRID = self.persistent_data.forecast.GRID.loc[
                self.block.metadata.primary.IJK
            ]

            for f in self.schema.block.extra_metadata_features:
                self.block.metadata.extra[f] = self.persistent_data.forecast.GRID[
                    f
                ].values

        else:
            cols = []
            if self.schema.block.extra_metadata_features is not None:
                cols = self.schema.block.extra_metadata_features

            self.block = BlockDataset(
                features=[],
                features_idx={},
                features_names=[],
                metadata=BlockMetadata(
                    primary=BlockPrimaryMetadata(
                        dt=[],
                        IJK=self.persistent_data.forecast.GRID.index.tolist(),
                    ),
                    extra={
                        f: self.persistent_data.forecast.GRID[f].values for f in cols
                    },
                    group_to_scenarios_mask=np.ones(
                        (len(self.persistent_data.forecast.GRID), 1),
                        dtype=np.bool_,
                    ),
                ),
            )

        self.persistent_data.forecast.GRID = None

    ##########################################################################
    ### Extra data management functions

    def add_extra_data(self) -> None:
        """Adds extra data"""
        self._add_mergers()
        self._add_region_mappers()

    def clear_extra_data(self) -> None:
        """Removes extra data"""
        self._remove_mergers()
        self._remove_region_mappers()

    ##########################################################################
    ### Mergers

    def _add_mergers(self) -> None:
        """
        Build and register merger callables for known level-pair relationships.
        """
        block_IJKs = None
        perf_IJKs = None
        well_ids = None
        group_ids = None
        perf_well_ids = None
        well_group_ids = None

        if self.well is not None:
            well_ids = self.well.metadata.primary.well_id
            well_group_ids = self.well.metadata.extra.get("well_parent", None)
        if self.group is not None:
            group_ids = self.group.metadata.primary.group_id
        if self.block is not None:
            block_IJKs = self.block.metadata.primary.IJK
        if self.perforation:
            if all(k in self.perforation.metadata.extra for k in ["I", "J", "K"]):
                perf_IJKs = list(
                    zip(
                        self.perforation.metadata.extra["I"],
                        self.perforation.metadata.extra["J"],
                        self.perforation.metadata.extra["K"],
                    )
                )
            perf_well_ids = self.perforation.metadata.extra.get("well_id", None)

        # WELL -> PERFORATION
        if (perf_well_ids is not None) and (well_ids is not None):
            self.mergers[("well", "perforation")] = get_merger(
                values=pd.Index(well_ids).get_indexer(perf_well_ids).astype(np.uint32),
                kind="indices",
            )
        # PERFORATION -> WELL
        if perf_well_ids is not None:
            self.mergers[("perforation", "well")] = get_merger(
                values=np.sort(np.unique(perf_well_ids, return_index=True)[1]).astype(
                    np.uint32
                ),
                kind="starts",
            )
        # GROUP -> WELL
        if (well_group_ids is not None) and (group_ids is not None):
            self.mergers[("group", "well")] = get_merger(
                values=pd.Index(group_ids)
                .get_indexer(well_group_ids)
                .astype(np.uint32),
                kind="indices",
            )
        # BLOCK -> PERFORATION
        if (block_IJKs is not None) and (perf_IJKs is not None):
            self.mergers[("block", "perforation")] = get_merger(
                values=pd.Index(block_IJKs).get_indexer(perf_IJKs).astype(np.uint32),
                kind="indices",
            )

    def _remove_mergers(self) -> None:
        """Removes all mergers"""
        self.mergers = {}

    ##########################################################################
    ### Region Mappers

    def _add_region_mappers(self) -> None:
        """
        If region data is available:
        - Adds region ids to perforation data from block data
        - Adds mapping tuples for fast access to blocks or perforations
          in a certain region
        """

        has_block = self.block is not None
        has_perforation = self.perforation is not None

        if has_block:
            for kw in list(self.block.metadata.extra.keys()):
                if not kw.endswith("NUM"):
                    continue

                self.block.metadata.extra[f"{kw}_MAPPER"] = group_indices(
                    self.block.metadata.extra[kw]
                )

                if not has_perforation:
                    continue

                self.perforation.metadata.extra[kw] = self.mergers[
                    ("block", "perforation")
                ](X=self.block.metadata.extra[kw])

                self.perforation.metadata.extra[f"{kw}_MAPPER"] = group_indices(
                    self.perforation.metadata.extra[kw]
                )

    def _remove_region_mappers(self) -> None:
        """Removes metadata features added by `_add_region_mappers`"""

        has_block = self.block is not None
        has_perforation = self.perforation is not None

        if has_block:
            for kw in list(self.block.metadata.extra.keys()):
                if not kw.endswith("MAPPER"):
                    continue
                del self.block.metadata.extra[kw]

        if has_perforation:
            for kw in list(self.perforation.metadata.extra.keys()):
                if not kw.endswith("MAPPER"):
                    continue
                del self.perforation.metadata.extra[kw]

    ##########################################################################
    ### Class initialization functions

    @classmethod
    def from_configs_paths(
        cls,
        path_config_path: Path,
        schema_path: Path,
    ) -> "Dataset":
        """
        Initializes Dataset from configuration data stored in YAML files

        Args:
            path_config_path (Path):
                Path to PathConfig as YAML file.
            schema_path (Path):
                Path to DatasetSchema as YAML file.

        Returns:
            Dataset:
                Dataset with initialized configurations.
        """

        return cls(
            path_config=read_yaml(path_config_path),
            schema=read_yaml(schema_path),
        )
