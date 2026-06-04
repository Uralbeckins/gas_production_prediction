"""UNSMRY file parser for TNavigator simulation model output files."""

import gc
import io
import mmap
from pathlib import Path
from typing import *

import ecl_data_io
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm.std import tqdm

from ...data.simple import DataLevel
from ...errors import ParsingError
from ...logger import get_logger
from ..base import BaseParser

logger = get_logger("omega_parser.extra_parsers")


class UNSMRYParser(BaseParser):
    """
    Parses UNSMRY file (with corresponding SMSPEC file).

    This version is optimized primarily for the single-worker case, because
    the observed bottleneck is file I/O latency inside the inner read loop.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        verbose: Literal[0, 1, 2] = 1,
        do_cleaning: bool = False,
    ) -> None:
        """
        Initialize the UNSMRY parser.

        Args:
            data_dir (Optional[Path], optional):
                Path to directory containing data files.
            verbose (Literal[0, 1, 2]):
                Logging verbosity level (0=silent, 1=info, 2=debug).
            do_cleaning (bool):
                Whether to do cleaning (like in Cleaner class).
                Defaults to False.
        """
        super().__init__(data_dir=data_dir, verbose=verbose, do_cleaning=do_cleaning)
        self.path: Optional[Path] = None
        self._skip_mask: Optional[np.ndarray] = None

    @staticmethod
    def _add_duplicate_id_field(df: pd.DataFrame) -> pd.DataFrame:
        """Add a duplicate ID field to handle duplicate column names in MultiIndex."""
        cols = df.columns

        if isinstance(cols, pd.MultiIndex):
            existing_names = list(cols.names)
            col_tuples = cols.tolist()
        else:
            existing_names = [cols.name] if cols.name else [None]
            col_tuples = [(col,) for col in cols]

        new_names = existing_names + ["duplicate_id"]

        seen: Dict[Tuple[str, ...], int] = {}
        new_cols = []

        for col_tuple in col_tuples:
            if col_tuple in seen:
                seen[col_tuple] += 1
            else:
                seen[col_tuple] = 0
            new_cols.append(col_tuple + (seen[col_tuple],))

        df.columns = pd.MultiIndex.from_tuples(new_cols, names=new_names)
        return df

    def _locate(self, extension: str) -> Path:
        """
        Locate a single file with given extension inside data_dir.

        Args:
            extension (str):
                File extension like '.smspec' or '.unsmry'.

        Returns:
            Path:
                Located path.

        Raises:
            FileNotFoundError:
                If no file is found.
            RuntimeError:
                If multiple files are found.
        """
        files = [
            file_path
            for file_path in self.data_dir.rglob("*")
            if file_path.is_file() and file_path.suffix.lower() == extension.lower()
        ]

        if len(files) == 0:
            msg = f"data_dir does not contain {extension} file: {self.data_dir}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if len(files) > 1:
            msg = f"data_dir contains multiple ({len(files)}) {extension} files: {self.data_dir}"
            logger.error(msg)
            raise RuntimeError(msg)

        if self.verbose >= 1:
            logger.info(f"Located {extension} file: {files[0]}")

        return Path(files[0])

    def _resolve_file_path(
        self,
        rel_or_abs_path: Optional[Path],
        extension: str,
    ) -> Path:
        """
        Resolve user-provided or auto-located file path.

        Args:
            rel_or_abs_path (Optional[Path]):
                Relative or absolute path.
            extension (str):
                Expected extension, e.g. '.smspec'.

        Returns:
            Path:
                Resolved path.
        """
        if rel_or_abs_path is None:
            path = self._locate(extension=extension)
        else:
            path = Path(rel_or_abs_path)
            if not path.is_absolute():
                path = self.data_dir / path

        if not path.is_file():
            msg = f"Expected a file path, got: {path}"
            logger.error(msg)
            raise ValueError(msg)

        if path.suffix.lower() != extension.lower():
            msg = f"Expected {extension} file, got {path.suffix}: {path}"
            logger.error(msg)
            raise ValueError(msg)

        return path

    @staticmethod
    def _decode_ecl_string(x) -> str:
        """Decode a bytes/string field from Eclipse-style binary records."""
        if isinstance(x, (bytes, bytearray)):
            return x.decode("UTF-8", errors="ignore").strip()
        return str(x).strip()

    def _read_smspec(
        self,
        rel_file_path_to_smspec: Optional[Path] = None,
    ) -> pd.DataFrame:
        """
        Read SMSPEC file.

        Args:
            rel_file_path_to_smspec (Optional[Path], optional):
                Path to SMSPEC file relative to data_dir or absolute.
                If None, file is auto-located.

        Returns:
            pd.DataFrame:
                SMSPEC data with columns KEYWORDS, NAMES, NUMS.
        """
        if self.verbose >= 1:
            logger.info("---> Reading .SMSPEC file ...")

        # Optional CSV cache
        if rel_file_path_to_smspec is None:
            cached_path = self.data_dir / "smspec.csv"
            if cached_path.exists():
                if self.verbose >= 1:
                    logger.info("Found parsed .SMSPEC data: smspec.csv")
                    logger.info("<--- .SMSPEC file has been read")
                return pd.read_csv(cached_path)

        path = self._resolve_file_path(rel_file_path_to_smspec, ".smspec")
        self.path = path

        raw_data = ecl_data_io.read(path)

        wanted = {"KEYWORDS", "NAMES", "NUMS"}
        df_dict = {}

        for key, data in raw_data:
            if isinstance(key, (bytes, bytearray)):
                norm_key = key.decode("UTF-8", errors="ignore").strip()
            else:
                norm_key = str(key).strip()

            if norm_key in wanted:
                if hasattr(data, "dtype") and getattr(data.dtype, "str", "").startswith(
                    ">"
                ):
                    data = data.astype(data.dtype.str.replace(">", "<"))
                df_dict[norm_key] = data

        if not {"KEYWORDS", "NAMES", "NUMS"}.issubset(df_dict):
            msg = (
                f"SMSPEC file is missing required blocks. Found: {list(df_dict.keys())}"
            )
            logger.error(msg)
            raise ParsingError(msg)

        df = pd.DataFrame(df_dict)

        df["KEYWORDS"] = df["KEYWORDS"].map(self._decode_ecl_string)
        df["NAMES"] = df["NAMES"].map(self._decode_ecl_string)

        # Region keywords like ROIP, RGIP -> "region X"
        region_mask = df["KEYWORDS"].str.match(r"R.[^F]")
        if region_mask.any():
            df.loc[region_mask, "NAMES"] = df.loc[region_mask, "NUMS"].map(
                lambda x: f"region {x}"
            )

        # Region-to-region flow transfer keywords like ROFT, RGFT
        # NUMS are encoded as: IR1 + 32768 * (IR2 + 10)
        flow_mask = df["KEYWORDS"].str.match(r"R.FT$")
        if flow_mask.any() and region_mask.any():
            ser_nums: NDArray[np.int_] = np.sort(df.loc[region_mask, "NUMS"].unique())

            encoded_map = {}
            for src in ser_nums:
                for dst in ser_nums:
                    encoded = int(src + ((dst + 10) << 15))
                    encoded_map[encoded] = f"[{src}]->[{dst}]"

            mapped = df.loc[flow_mask, "NUMS"].map(encoded_map)
            df.loc[flow_mask, "NAMES"] = mapped.where(
                mapped.notna(), df.loc[flow_mask, "NAMES"]
            )

        # Aquifer keywords
        aquifer_mask = df["KEYWORDS"].str.startswith("A")
        if aquifer_mask.any():
            df.loc[aquifer_mask, "NAMES"] = df.loc[aquifer_mask, "NUMS"].map(
                lambda x: f"aquifer {x}"
            )

        if self.verbose >= 1:
            logger.info("<--- .SMSPEC file has been read")

        # Cache parsed version
        df.to_csv(self.data_dir / "smspec.csv", index=False)

        return df

    def _preprocess_unsmry(
        self,
        df_smspec: pd.DataFrame,
        rel_file_path_to_unsmry: Optional[Path] = None,
    ) -> np.ndarray:
        """
        Determine the starting positions for each PARAMS group in .UNSMRY file.

        Args:
            df_smspec (pd.DataFrame):
                Dataframe with SMSPEC data.
            rel_file_path_to_unsmry (Optional[Path], optional):
                Relative or absolute path to UNSMRY file.
                If None, file is auto-located.

        Returns:
            np.ndarray:
                PARAMS section positions as uint64 array.
        """
        path = self._resolve_file_path(rel_file_path_to_unsmry, ".unsmry")
        self.path = path

        n_features = int(df_smspec.shape[0])
        group_size = 1000

        n_full_groups, left_size = divmod(n_features, group_size)
        group_sizes = [group_size] * n_full_groups
        if left_size:
            group_sizes.append(left_size)

        if not group_sizes:
            msg = "SMSPEC appears to contain zero features."
            logger.error(msg)
            raise ParsingError(msg)

        n_groups = len(group_sizes)

        # Total float32 slots in one PARAMS block, including 2 padding floats
        # between adjacent groups.
        total_floats = n_features + 2 * (n_groups - 1)

        skip_mask = np.ones(total_floats, dtype=bool)
        cursor = 0
        for size in group_sizes[:-1]:
            cursor += size
            skip_mask[cursor : cursor + 2] = False
            cursor += 2

        self._skip_mask = skip_mask

        positions: List[int] = []

        with open(path, "rb") as f:
            f.seek(0, io.SEEK_END)
            file_size = f.tell()

            f.seek(0, io.SEEK_SET)
            while True:
                row = f.read(4)
                if row == b"":
                    msg = "Could not find first 'MS  ' marker in UNSMRY file."
                    logger.error(msg)
                    raise ParsingError(msg)
                if row == b"MS  ":
                    break

            # Kept from your original parsing logic
            shift1 = 9 + 12 + 4 - 1
            shift2 = 9 - 1

            while True:
                f.seek(16, io.SEEK_CUR)
                positions.append(f.tell())

                f.seek(total_floats * 4 + shift1 * 4, io.SEEK_CUR)

                if f.tell() > file_size:
                    break

                row = f.read(4)
                if row != b"MS  ":
                    f.seek(shift2 * 4, io.SEEK_CUR)
                    row = f.read(4)
                    if row != b"MS  ":
                        msg = (
                            f"Unexpected marker while scanning UNSMRY at byte offset "
                            f"{f.tell()}: got {row!r}, expected b'MS  '."
                        )
                        logger.error(msg)
                        raise ParsingError(msg)

        return np.asarray(positions, dtype=np.uint64)

    def _read_unsmry(
        self,
        df_smspec: pd.DataFrame,
        positions: np.ndarray,
        keywords: Optional[Dict[DataLevel, List[str]]] = None,
        io_mode: Literal["preload", "mmap", "stream"] = "mmap",
        sort_positions: bool = True,
    ) -> Dict[Union[DataLevel, str], pd.DataFrame]:
        """
        Read UNSMRY file in single-worker mode.

        Args:
            df_smspec (pd.DataFrame):
                Dataframe with SMSPEC data.
            positions (np.ndarray):
                PARAMS section positions.
            keywords (Dict[DataLevel, List[str]]):
                Maps data level to its mnemonics to parse. If None, all mnemonics are kept.
            io_mode (Literal["preload", "mmap", "stream"]):
                How to access the file:
                    - "preload": read whole file into memory once
                    - "mmap": memory-map file
                    - "stream": classic seek + readinto loop
            sort_positions (bool):
                If True, sort positions before reading for more sequential access.
                Output order is restored automatically.

        Returns:
            Dict[Union[DataLevel, str], pd.DataFrame]:
                Parsed data indexed by datetime for each data level.
        """
        if self.verbose >= 1:
            logger.info(f"---> Reading .UNSMRY file using io_mode={io_mode!r} ...")

        if self.path is None:
            raise RuntimeError("UNSMRY path is not initialized.")
        if self._skip_mask is None:
            raise RuntimeError(
                "SKIP mask is not initialized. Run _preprocess_unsmry first."
            )

        skip_mask = self._skip_mask

        value_mask: Optional[Dict[DataLevel, np.ndarray]] = None
        if keywords is not None:
            uniques = df_smspec["KEYWORDS"].unique()
            for k, v in keywords.items():
                cols = [i for i in v if i not in uniques]
                if cols:
                    msg = f"LEVEL={k}| Some of the keywords does not exist: {cols}"
                    logger.error(msg)
                    raise RuntimeError(msg)

            value_mask = {
                k: (
                    df_smspec["KEYWORDS"]
                    .isin(["TIME", "YEAR", "MONTH", "DAY"] + v)
                    .to_numpy()
                )
                for k, v in keywords.items()
            }

        n_total_floats = len(skip_mask)
        read_size = n_total_floats * 4
        n_rows = len(positions)

        if value_mask is not None:
            n_cols = {k: int(v.sum()) for k, v in value_mask.items()}
            columns_frame = {
                k: df_smspec.loc[v, ["KEYWORDS", "NAMES"]]
                for k, v in value_mask.items()
            }
        else:
            n_cols = {"all": int(skip_mask.sum())}
            columns_frame = {"all": df_smspec.loc[:, ["KEYWORDS", "NAMES"]]}

        output = {k: np.empty((n_rows, v), dtype=np.float32) for k, v in n_cols.items()}

        # Sort for better read locality, but preserve original output order.
        if sort_positions:
            order = np.argsort(positions)
            positions_sorted = positions[order]
        else:
            order = np.arange(n_rows)
            positions_sorted = positions

        def decode_from_buffer(
            buf,
            pos: int,
        ) -> Union[Dict[DataLevel, np.ndarray], np.ndarray]:
            arr = np.frombuffer(
                buf,
                dtype=">f4",
                count=n_total_floats,
                offset=int(pos),
            )
            curr = arr[skip_mask].astype(np.float32, copy=False)
            if value_mask is not None:
                curr = {k: curr[v] for k, v in value_mask.items()}
            return curr

        # Read the entire file once. Best if the file fits in RAM.
        if io_mode == "preload":
            with open(self.path, "rb", buffering=16 * 1024 * 1024) as f:
                raw = f.read()

            for out_idx, pos in tqdm(
                zip(order, positions_sorted),
                total=n_rows,
                desc="Parsing each PARAMS section",
            ):
                if value_mask is not None:
                    for k, v in decode_from_buffer(raw, int(pos)).items():
                        output[k][out_idx] = v
                else:
                    output[out_idx] = decode_from_buffer(raw, int(pos))

        # Memory-map the file to avoid repeated read() calls in the inner loop.
        elif io_mode == "mmap":
            with (
                open(self.path, "rb") as f,
                mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as mm,
            ):
                try:
                    mm.madvise(mmap.MADV_SEQUENTIAL)
                except (AttributeError, OSError, ValueError):
                    pass

                for out_idx, pos in tqdm(
                    zip(order, positions_sorted),
                    total=n_rows,
                    desc="Parsing each PARAMS section",
                ):
                    if value_mask is not None:
                        for k, v in decode_from_buffer(mm, int(pos)).items():
                            output[k][out_idx] = v
                    else:
                        output[out_idx] = decode_from_buffer(mm, int(pos))

        # Fallback mode: still does I/O in loop, but uses readinto() to avoid
        # allocating a new bytes object every iteration.
        elif io_mode == "stream":
            buf = bytearray(read_size)
            mv = memoryview(buf)

            with open(self.path, "rb", buffering=16 * 1024 * 1024) as f:
                for out_idx, pos in tqdm(
                    zip(order, positions_sorted),
                    total=n_rows,
                    desc="Parsing each PARAMS section",
                ):
                    f.seek(int(pos), io.SEEK_SET)
                    n_read = f.readinto(mv)
                    if n_read != read_size:
                        msg = (
                            f"Short read at position {pos}: "
                            f"expected {read_size} bytes, got {n_read}"
                        )
                        logger.error(msg)
                        raise IOError(msg)

                    curr = np.frombuffer(buf, dtype=">f4")[skip_mask].astype(
                        np.float32, copy=False
                    )
                    if value_mask is not None:
                        for k, v in value_mask.items():
                            output[k][out_idx] = curr[v]
                    else:
                        output[out_idx] = curr
        else:
            raise ValueError(f"Unknown io_mode: {io_mode!r}")

        data = {}
        for k in columns_frame:

            columns = pd.MultiIndex.from_frame(columns_frame[k])
            data[k] = pd.DataFrame(output[k], columns=columns)
            del output[k]
            gc.collect()
            data[k] = self._add_duplicate_id_field(data[k])

            try:
                year = (
                    data[k]
                    .xs("YEAR", axis=1, level=0)
                    .iloc[:, 0]
                    .to_numpy(dtype=np.uint16)
                )
                month = (
                    data[k]
                    .xs("MONTH", axis=1, level=0)
                    .iloc[:, 0]
                    .to_numpy(dtype=np.uint8)
                )
                day = (
                    data[k]
                    .xs("DAY", axis=1, level=0)
                    .iloc[:, 0]
                    .to_numpy(dtype=np.uint8)
                )
            except Exception as e:
                msg = (
                    f"Failed to extract YEAR/MONTH/DAY columns for datetime index: {e}"
                )
                logger.error(msg)
                raise ParsingError(msg) from e

            data[k].index = pd.to_datetime(
                {"year": year, "month": month, "day": day},
                errors="coerce",
            )

            data[k].drop(
                columns=["YEAR", "MONTH", "DAY"],
                level=0,
                inplace=True,
                errors="ignore",
            )

        if self.verbose >= 1:
            logger.info("<--- .UNSMRY file has been read")

        return data

    def read(
        self,
        keywords: Optional[Dict[DataLevel, List[str]]] = None,
        rel_file_path_to_smspec: Optional[Path] = None,
        rel_file_path_to_unsmry: Optional[Path] = None,
        io_mode: Literal["preload", "mmap", "stream"] = "mmap",
        sort_positions: bool = True,
    ) -> pd.DataFrame:
        """
        Read and parse related SMSPEC and UNSMRY files.

        Args:
            keywords (Dict[DataLevel, List[str]]):
                Maps data level to its mnemonics to parse. If None, all mnemonics are kept.
            rel_file_path_to_smspec (Optional[Path]):
                Relative or absolute path to SMSPEC.
            rel_file_path_to_unsmry (Optional[Path]):
                Relative or absolute path to UNSMRY.
            io_mode (Literal["preload", "mmap", "stream"]):
                I/O strategy for UNSMRY parsing.
            sort_positions (bool):
                Whether to sort byte offsets before reading.

        Returns:
            pd.DataFrame:
                Parsed data.
        """
        try:
            df_smspec = self._read_smspec(rel_file_path_to_smspec)
            positions = self._preprocess_unsmry(df_smspec, rel_file_path_to_unsmry)
            data = self._read_unsmry(
                df_smspec=df_smspec,
                positions=positions,
                keywords=keywords,
                io_mode=io_mode,
                sort_positions=sort_positions,
            )
            return data

        except FileNotFoundError as e:
            msg = f"File {self.path} not found"
            logger.error(f"{msg}: {e}")
            raise FileNotFoundError(msg) from e

        except IOError as e:
            msg = "An I/O error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise IOError(msg) from e

        except ParsingError as e:
            msg = "A parsing error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise ParsingError(msg) from e

        except Exception as e:
            msg = "An unexpected error occurred while reading file"
            logger.error(f"{msg}: {e}")
            raise Exception(msg) from e
