from configparser import ConfigParser
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ...errors import ParsingError
from ...logger import logger
from .base import BaseResParser


class OutsolTsMapsParser(BaseResParser):
    """
    Parses outsol_ts_maps.res file (with corresponding .meta file)
    """

    def _read_resfile(
        self,
        path: Path,
        metaconfig: ConfigParser,
        history_metaconfig: Optional[ConfigParser],
        blocks: Union[int, np.ndarray, Path],
        features: Union[int, List[str]],
        keep_features_order: bool,
        endianness: str = "<",
        selected_features: Optional[List[str]] = None,
        selected_timestamps: Optional[List[str]] = None,
        output_format: Literal["dataframe", "tensor"] = "dataframe",
        dimensions: Optional[Tuple[int, int, int]] = None,
    ) -> Union[pd.DataFrame, Dict[str, Any]]:
        """
        Reads RES file.

        Args:
            path (Path):
                Path to .res file.
            metaconfig (ConfigParser):
                Contents of the parsed .meta file.
            history_metaconfig (Optional[ConfigParser]):
                Contents of the parsed .meta file for the history model (if
                history_data_dir is specified). Defaults to None.
            blocks (Union[int, Path]):
                Can be either of the following:
                    int:
                        Number of active blocks in the grid.
                    np.ndarray:
                        Numpy array with ints of shape (n_blocks, 3) with
                        coordinates data for active blocks.
                    Path:
                        Path to a .xyz file with coordinates data for active
                        blocks.
            features (Union[int, List[str]]):
                Can be either of the following:
                    int:
                        Number of mnemonics in the .res file.
                    List[str]:
                        List with mnemonics names.
            keep_features_order (bool):
                Whether to keep the order of features specified in the
                corresponding argument.
            selected_features (Optional[List[str]]):
                List of feature names to extract. If None, all features are
                extracted. Requires `features` to be List[str] (not int).
            selected_timestamps (Optional[List[str]]):
                List of timestamps (in "YYYY-MM-DD" format) to extract.
                If None, all timestamps are extracted.
            output_format (Literal["dataframe", "tensor"]):
                Output format. Either "dataframe" (pandas DataFrame) or
                "tensor" (dictionary with numpy tensor). Defaults to
                "dataframe".
            dimensions (Optional[Tuple[int, int, int]]):
                Grid dimensions (NX, NY, NZ). Required when output_format
                is "tensor".

        Returns:
            Union[pd.DataFrame, Dict[str, Any]]:
                If output_format is "dataframe": pandas DataFrame.
                If output_format is "tensor": dictionary with keys:
                    - "data": numpy tensor of shape
                      (n_timestamps, NX, NY, NZ, n_features) or
                      (n_timestamps, NX, NY, NZ) for single feature
                    - "features": list of feature names (or single name)
                    - "timestamps": list of timestamps in "YYYY-MM-DD" format
                    - "active_mask": boolean array of shape (NX, NY, NZ)
        """
        if output_format not in ("dataframe", "tensor"):
            msg = (
                f"output_format must be 'dataframe' or 'tensor', got '{output_format}'"
            )
            logger.error(msg)
            raise ValueError(msg)

        if output_format == "tensor":
            if dimensions is None:
                msg = "dimensions (NX, NY, NZ) must be provided when output_format='tensor'"
                logger.error(msg)
                raise ValueError(msg)
            if not (
                isinstance(dimensions, tuple)
                and len(dimensions) == 3
                and all(isinstance(d, int) and d > 0 for d in dimensions)
            ):
                msg = (
                    "dimensions must be a tuple of 3 positive integers (NX, NY, NZ), "
                    f"got {dimensions}"
                )
                logger.error(msg)
                raise ValueError(msg)
            if isinstance(blocks, int):
                msg = "blocks must be np.ndarray or Path (not int) when output_format='tensor'"
                logger.error(msg)
                raise ValueError(msg)

        if self.verbose >= 1:
            logger.info("---> Reading .res file ...")

        if not isinstance(path, Path):
            msg = f"path must be a Path, got {type(path)}"
            logger.error(msg)
            raise TypeError(msg)
        elif not path.is_file():
            msg = f"path must be a path to a file: {path}"
            logger.error(msg)
            raise ValueError(msg)
        elif path.suffix.lower() != ".res":
            msg = f"path must be a .res file, got {path.suffix}"
            logger.error(msg)
            raise ValueError(msg)

        last_history_timestamp = None
        if history_metaconfig is not None:
            last_history_timestamp = pd.to_datetime(
                list(history_metaconfig["timesteps"])[-1], format="%d.%m.%Y"
            )

        key = (
            "requested_timesteps"
            if "requested_timesteps" in metaconfig
            else "timesteps"
        )
        all_timestamps = pd.to_datetime(list(metaconfig[key]), format="%d.%m.%Y")
        if last_history_timestamp is not None:
            all_timestamps = all_timestamps[all_timestamps >= last_history_timestamp]

        all_timestamps = all_timestamps.astype(str).tolist()
        n_all_timestamps = len(all_timestamps)

        if isinstance(features, int):
            n_all_features = features
            all_columns = [f"F{i}" for i in range(n_all_features)]
            if selected_features is not None:
                msg = (
                    "selected_features requires `features` to be List[str], "
                    f"got int ({features})"
                )
                logger.error(msg)
                raise TypeError(msg)
        elif isinstance(features, list):
            if keep_features_order:
                all_columns = features
            else:
                features_order = list(metaconfig["properties"])
                for feat in features:
                    if feat.lower() not in features_order:
                        msg = f"Feature {feat} does not exist in .meta file"
                        logger.error(msg)
                        raise ParsingError(msg)
                all_columns = sorted(
                    features, key=lambda feat: features_order.index(feat.lower())
                )
            n_all_features = len(all_columns)
        else:
            msg = f"features must be int, List[str], got {type(features)}"
            logger.error(msg)
            raise TypeError(msg)

        if selected_features is not None:
            for feat in selected_features:
                if feat not in all_columns:
                    msg = (
                        f"Selected feature '{feat}' not found in available "
                        f"features: {all_columns}"
                    )
                    logger.error(msg)
                    raise ParsingError(msg)
            feature_indices = np.array(
                [all_columns.index(f) for f in selected_features]
            )
            output_columns = selected_features
        else:
            feature_indices = None
            output_columns = all_columns

        if selected_timestamps is not None:
            for ts in selected_timestamps:
                if ts not in all_timestamps:
                    msg = (
                        f"Selected timestamp '{ts}' not found in available "
                        f"timestamps"
                    )
                    logger.error(msg)
                    raise ParsingError(msg)
            timestamp_indices = np.array(
                [all_timestamps.index(ts) for ts in selected_timestamps]
            )
            output_timestamps = selected_timestamps
        else:
            timestamp_indices = None
            output_timestamps = all_timestamps

        if isinstance(blocks, int):
            coordinates = None
            n_blocks = blocks
        elif isinstance(blocks, np.ndarray):
            if not ((blocks.ndim == 2) and (blocks.shape[1] == 3)):
                msg = f"blocks array must be of shape (n_blocks, 3), got {blocks.shape}"
                logger.error(msg)
                raise ValueError(msg)
            if not np.issubdtype(blocks.dtype, np.integer):
                msg = f"blocks array must contain only integers, got {blocks.dtype}"
                logger.error(msg)
                raise ValueError(msg)
            coordinates = blocks
            print(coordinates.shape)
            n_blocks = coordinates.shape[0]
        elif isinstance(blocks, Path):
            with open(blocks, "r") as f:
                coordinates = np.array(
                    list(map(lambda x: x.strip().split(" ")[:3], f.readlines()[5:]))
                ).astype(int)
            print(coordinates.shape)
            n_blocks = coordinates.shape[0]
        else:
            msg = f"blocks must be int, np.ndarray or Path, got {type(blocks)}"
            logger.error(msg)
            raise TypeError(msg)

        if output_format == "tensor" and coordinates is not None:
            NX, NY, NZ = dimensions
            max_coords = coordinates.max(axis=0)
            if max_coords[0] > NX or max_coords[1] > NY or max_coords[2] > NZ:
                msg = (
                    f"Block coordinates exceed grid dimensions. "
                    f"Max coordinates: (I={max_coords[0]}, J={max_coords[1]}, K={max_coords[2]}), "
                    f"dimensions: (NX={NX}, NY={NY}, NZ={NZ})"
                )
                logger.error(msg)
                raise ValueError(msg)
            min_coords = coordinates.min(axis=0)
            if min_coords[0] < 1 or min_coords[1] < 1 or min_coords[2] < 1:
                msg = (
                    f"Block coordinates must be >= 1. "
                    f"Min coordinates: (I={min_coords[0]}, J={min_coords[1]}, K={min_coords[2]})"
                )
                logger.error(msg)
                raise ValueError(msg)

        n_all_elements = n_blocks * n_all_timestamps * n_all_features
        n_all_bytes = n_all_elements * 8
        dtype = f"{endianness}f8"
        bytes_per_timestamp = n_all_features * n_blocks * 8

        with open(path, "rb") as f:
            f.seek(0, 2)
            file_size = f.tell()
            if n_all_bytes > file_size:
                raise ParsingError(
                    f"Requested {n_all_bytes} bytes but file only contains "
                    f"{file_size} bytes. Check n_blocks ({n_blocks}), "
                    f"features ({n_all_features}) or "
                    f"timestamps ({n_all_timestamps})."
                )

            data_start_offset = file_size - n_all_bytes

            if timestamp_indices is not None:
                timestamp_data_list = []
                for ts_idx in timestamp_indices:
                    ts_offset = data_start_offset + ts_idx * bytes_per_timestamp
                    f.seek(ts_offset)
                    raw = f.read(bytes_per_timestamp)
                    if len(raw) != bytes_per_timestamp:
                        raise ParsingError(
                            f"Expected {bytes_per_timestamp} bytes for "
                            f"timestamp index {ts_idx}, got {len(raw)}"
                        )
                    ts_data = np.frombuffer(raw, dtype=dtype).reshape(
                        (n_all_features, n_blocks)
                    )
                    timestamp_data_list.append(ts_data)
                data = np.stack(timestamp_data_list, axis=0)
                n_output_timestamps = len(timestamp_indices)
            else:
                f.seek(data_start_offset)
                raw = f.read(n_all_bytes)
                if len(raw) != n_all_bytes:
                    raise ParsingError(f"Expected {n_all_bytes} bytes, got {len(raw)}")
                data = np.frombuffer(raw, dtype=dtype).reshape(
                    (n_all_timestamps, n_all_features, n_blocks)
                )
                n_output_timestamps = n_all_timestamps

        if feature_indices is not None:
            data = data[:, feature_indices, :]

        n_output_features = len(output_columns)
        logger.info(
            f"Number of elements extracted: "
            f"{n_output_timestamps * n_output_features * n_blocks}"
        )

        if output_format == "tensor":
            NX, NY, NZ = dimensions
            tensor = np.full(
                (n_output_timestamps, NX, NY, NZ, n_output_features),
                0,
                dtype=np.float64,
            )
            active_mask = np.zeros((NX, NY, NZ), dtype=bool)

            for block_idx in range(n_blocks):
                i, j, k = coordinates[block_idx] - 1
                tensor[:, i, j, k, :] = data[:, :, block_idx]
                active_mask[i, j, k] = True

            if n_output_features == 1:
                tensor = tensor[..., 0]
                features_out = output_columns[0]
            else:
                features_out = output_columns

            timestamps_formatted = [
                pd.to_datetime(ts, format="%Y-%m-%d").strftime("%Y-%m-%d")
                for ts in output_timestamps
            ]

            if self.verbose >= 1:
                logger.info("<--- .res file has been read")

            return {
                "data": tensor,
                "features": features_out,
                "timestamps": timestamps_formatted,
                "active_mask": active_mask,
            }

        data = pd.DataFrame(
            data.transpose((0, 2, 1)).reshape(
                (n_output_timestamps * n_blocks, n_output_features)
            ),
            columns=output_columns,
            copy=False,
        )

        timestamps_dt = pd.to_datetime(output_timestamps, format="%Y-%m-%d")
        data["timestamp"] = np.repeat(timestamps_dt, n_blocks)
        data["block_id"] = np.tile(np.arange(n_blocks), n_output_timestamps)

        if coordinates is not None:
            data["I"] = np.tile(coordinates[:, 0], n_output_timestamps)
            data["J"] = np.tile(coordinates[:, 1], n_output_timestamps)
            data["K"] = np.tile(coordinates[:, 2], n_output_timestamps)

        base_cols = ["timestamp", "block_id"]
        coord_cols = ["I", "J", "K"] if coordinates is not None else []
        data = data[base_cols + coord_cols + output_columns]

        if self.verbose >= 1:
            logger.info("<--- .res file has been read")

        return data
