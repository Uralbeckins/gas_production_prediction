"""Preparation component for processing perforation data"""

import gc
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
from tqdm.std import tqdm

from ....data_extractors import UNSMRYDataExtractor
from ....logger import get_logger
from ....parsers import UNSMRYParser
from ....data.block import BlockData
from ....utils.common import save_pkl
from ....utils.constant import DataLevel
from .base import BaseComponent

logger = get_logger("omega_parser.pipeline1")


class ResultsParsingComponent(BaseComponent):
    """
    Component for parsing results files, creating a separate file with
    parsed data for each requested data level.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def _add_well_IJK(
        self,
        data: Dict[DataLevel, pd.DataFrame],
        scenario: str,
        level: DataLevel,
    ) -> None:
        """Adds well_IJK to perforation data from parsed .DATA file"""

        if not level == DataLevel.perforation:
            return

        p = self._get_save_path() / scenario / "DATA" / "perforation.parquet"
        if not p.exists():
            msg = "Can not add well_IJK column since parsed perforation data from .DATA file does not exist"
            logger.error(msg)
            raise FileNotFoundError(msg)

        df_tmp = pd.read_parquet(p)
        df_tmp = (
            df_tmp.groupby(["well_id"])["well_IJK"]
            .unique()
            .reset_index()
            .explode("well_IJK")
        )
        df_tmp["conn_id"] = (
            df_tmp.groupby("well_id").cumcount().astype("string[pyarrow]")
        )
        df_tmp[["I", "J", "K"]] = df_tmp["well_IJK"].str.split("_").tolist()
        df_tmp["I"] = np.array(df_tmp["I"].str.split("-").tolist())[:, 1]
        df_tmp[["I", "J", "K"]] = df_tmp[["I", "J", "K"]].astype(pd.UInt16Dtype())
        df_tmp["well_IJK"] = df_tmp["well_IJK"].astype("string[pyarrow]")
        data[level] = data[level].merge(df_tmp, on=["well_id", "conn_id"], how="left")
        del data[level]["conn_id"]
        del df_tmp
        gc.collect()

    def _parse_blocks_coordinates(self) -> None:
        """Parses a txt file with blocks coordinates and saves it"""

        if self.config.blocks_coordinates_file_path is None:
            return

        save_path = self._get_save_path() / "blocks_coords.pkl"
        if save_path.exists():
            return

        logger.info("Parsing blocks coordinates file ...")
        with open(self.config.blocks_coordinates_file_path, "r") as f:
            data = np.array(
                list(map(lambda x: x.strip().split(), f.readlines())), dtype=np.uint16
            )

        save_pkl(path=save_path, data=data)
        logger.info("Done")

    def parse(
        self,
        scenario: str,
        data_dir: Path,
        output_dir: Path,
    ) -> None:
        """
        Parse UNSMRY data for a specific scenario.

        Args:
            scenario (str):
                The scenario name.
            data_dir (Path):
                Directory containing the results files.
            output_dir (Path):
                Directory where parsed data will be saved.
        """

        output_dir.mkdir(exist_ok=True, parents=False)
        output_dir = output_dir / "RESULTS"
        output_dir.mkdir(exist_ok=True, parents=False)

        parser = UNSMRYParser(data_dir=data_dir, verbose=0)

        df_smspec = None

        if self.config.mnemonics_groups is not None:
            groups = self.config.mnemonics_groups.copy()
            for level in self.config.mnemonics:
                if level not in [k for v in groups for k in v]:
                    groups.append([level])
        else:
            groups = [[k] for k in self.config.mnemonics]

        tbar = tqdm(
            groups,
            desc="Parsing .UNSMRY data for each data level group...",
        )

        for levels in tbar:
            levels_ = [k.value for k in levels]
            tbar.set_postfix({"levels": "|".join(levels_)})

            save_paths = {
                k: (output_dir / f"{k.value}.parquet", output_dir / f"{k.value}.pkl")
                for k in levels
            }
            if all(any(k.exists() for k in v) for v in save_paths.values()):
                logger.info(
                    f"Parsed TNav model data for levels {levels_} already exists for scenario {scenario}"
                )
                continue
            rem_levels = [
                k for k in levels if not any(v.exists() for v in save_paths[k])
            ]

            if df_smspec is None:
                df_smspec = parser._read_smspec()
                positions = parser._preprocess_unsmry(df_smspec)

            data = parser._read_unsmry(
                df_smspec=df_smspec,
                positions=positions,
                keywords={k: list(self.config.mnemonics[k].keys()) for k in rem_levels},
                io_mode=self.config.io_mode,
            )

            if self.config.verbose:
                logger.info(f"Data has been parsed")

            data = UNSMRYDataExtractor().extract_data(
                data=data,
                level_to_keywords={k: self.config.mnemonics[k] for k in data},
                verbose=0,
            )
            if self.config.verbose:
                logger.info(f"Data has been extracted")

            while len(data) > 0:
                k = rem_levels.pop()

                # Add well_IJK column if it is a perforation level
                self._add_well_IJK(data, scenario, k)

                if isinstance(data[k], pd.DataFrame):
                    data[k] = data[k].loc[data[k]["dt"] >= self.config.start_timestamp]
                    data[k].to_parquet(
                        output_dir / f"{k.value}.parquet", engine="pyarrow", index=False
                    )
                elif isinstance(data[k], BlockData):
                    indices = [
                        i
                        for i, k in enumerate(data[k].timestamps)
                        if k >= self.config.start_timestamp
                    ]
                    data[k].values = data[k].values[indices]
                    data[k].timestamps = [data[k].timestamps[i] for i in indices]
                    save_pkl(
                        data=data[k], path=output_dir / f"{k.value}.pkl", verbose=False
                    )
                else:
                    save_pkl(
                        data=data[k], path=output_dir / f"{k.value}.pkl", verbose=False
                    )
                if self.config.verbose:
                    logger.info(f"{k.value} data has been saved")
                del data[k]

    def _execute(self) -> None:

        self._parse_blocks_coordinates()

        self.parse(
            scenario="HISTORY",
            data_dir=self.config.data_dir / self.config.history_rel_dir,
            output_dir=self._get_save_path() / "HISTORY",
        )

        iterator = tqdm(
            self.config.scenarios,
            total=len(self.config.scenarios),
            desc="Parsing results data for each scenario",
        )
        iterator.set_postfix({"scenario": None})
        for scenario in iterator:
            iterator.set_postfix({"scenario": scenario})

            self.parse(
                scenario=scenario,
                data_dir=self.config.data_dir / self.config.scenarios_rel_dir[scenario],
                output_dir=self._get_save_path() / scenario,
            )
