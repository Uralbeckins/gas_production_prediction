"""DATA file parsing component"""

from pathlib import Path
from typing import *

import pandas as pd
from tqdm.std import tqdm

from ....context import ContextManager
from ....data.simple import DatafileGroups
from ....data.udq import UDQData
from ....data.vfp import VFPData
from ....logger import get_logger
from ....parsers import MainParser
from ....utils.common import read_pkl, save_pkl
from ....utils.constant import DATAFILE_GROUPS_IDENTIFIERS, NAMING_COLS
from .base import BaseComponent

logger = get_logger("omega_parser.pipeline1")


class DatafileParsingComponent(BaseComponent):
    """
    Component for parsing .DATA files, creating a connection and
    well data dataframes as the output.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def parse(
        self,
        scenario: str,
        data_dir: Path,
        rel_datafile_path: Path,
        output_dir: Path,
    ) -> None:
        """
        Parse TNav model data and RSM data for a specific scenario.

        Args:
            scenario (str):
                The scenario name.
            data_dir (Path):
                Directory containing the input data files.
            rel_datafile_path (Path):
                Relative path to a scenario .DATA file.
            output_dir (Path):
                Directory where parsed data will be saved.
        """

        output_dir.mkdir(exist_ok=True, parents=False)
        output_dir = output_dir / "DATA"
        output_dir.mkdir(exist_ok=True, parents=False)

        content_path = output_dir / "content.pkl"
        if scenario == "HISTORY":
            context_content_path = self._get_save_path() / "ContextContent_hist.pkl"
        else:
            context_content_path = self._get_save_path() / "ContextContent.pkl"

        mnemonics = (
            self.config.mnemonics
            if scenario != "HISTORY"
            else {DatafileGroups.perforation: []}
        )

        if all(
            (output_dir / f"{gr.value}{DatafileGroups.get_file_ext(gr)}").exists()
            for gr in mnemonics
        ):
            logger.info(
                f"Parsed TNav model data already exists for scenario {scenario}"
            )
        else:

            if content_path.exists():
                data = read_pkl(content_path, verbose=False)
                if self.config.verbose > 0:
                    logger.info(
                        f"Loaded parsed TNav model data for scenario {scenario}"
                    )
            else:
                if self.config.verbose > 0:
                    logger.info(f"Parsing TNav model data for scenario {scenario} ...")
                parser = MainParser(data_dir=data_dir, verbose=self.config.verbose - 1)
                data = parser.read(rel_file_path=rel_datafile_path)
                if self.config.verbose > 0:
                    logger.info("Parsed TNav model data")
                save_pkl(content_path, data, verbose=False)
                if self.config.verbose > 0:
                    logger.info("Saved parsed TNav model data")

            context = None
            if context_content_path.exists():
                if scenario == "HISTORY":
                    context = read_pkl(path=context_content_path, verbose=True)
                elif self._context is None:
                    self._context = read_pkl(path=context_content_path, verbose=True)
                    logger.info(
                        "Existing ContextContent with initialized non-schedule data "
                        "will be reused while extracting model data from scenarios"
                    )

            cm = ContextManager.from_parsed_content(
                content=data,
                context=self._context if context is None else context,
                verbose=self.config.verbose,
            )

            if scenario == "HISTORY" and context is None:
                context = cm.context
                context.schedule.clean_schedule_data()
                save_pkl(path=context_content_path, data=context, verbose=True)
            if scenario != "HISTORY" and self._context is None:
                self._context = cm.context
                self._context.schedule.clean_schedule_data()
                logger.info(
                    f"ContextContent with initialized non-schedule data for scenario {scenario} "
                    "will be reused while extracting model data for the rest of the scenarios"
                )
                save_pkl(path=context_content_path, data=self._context, verbose=True)

            cm.init_schedule_data()
            data = cm.accumulate()
            # self._context.schedule.clean_schedule_data()
            if self.config.verbose > 0:
                logger.info("Extracted TNav model data")

            for group in mnemonics:
                path = output_dir / f"{group.value}{DatafileGroups.get_file_ext(group)}"
                if path.exists():
                    continue
                if not isinstance(data[group], pd.DataFrame):
                    if isinstance(data[group], VFPData):
                        data[group].vfp_ids = data[group].vfp_ids[
                            data[group].vfp_ids.index >= self.config.start_timestamp
                        ]
                    if isinstance(data[group], UDQData):
                        data[group].udq_ids = data[group].udq_ids[
                            data[group].udq_ids.index >= self.config.start_timestamp
                        ]
                    save_pkl(path=path, data=data[group])
                    if self.config.verbose > 0:
                        logger.info(f"Saved {group.value} data")
                    continue
                if "timestamp" in data[group]:
                    data[group].rename(columns={"timestamp": "dt"}, inplace=True)
                    if self.config.start_timestamp is not None:
                        data[group] = data[group].loc[
                            data[group]["dt"] >= self.config.start_timestamp
                        ]
                if self.config.mnemonics[group] is None:
                    columns = data[group].columns.tolist()
                else:
                    columns = DATAFILE_GROUPS_IDENTIFIERS[group].copy()
                    columns += mnemonics[group]
                data[group] = data[group][columns]

                # Cast 'object' to 'string[pyarrow]'
                object_cols = (
                    data[group].dtypes[data[group].dtypes == "object"].index.tolist()
                )
                data[group][object_cols] = data[group][object_cols].astype(
                    "string[pyarrow]"
                )

                # Truncate names
                if self.config.name_max_length is not None:
                    for col in data[group].columns:
                        if not any([v in col for v in NAMING_COLS]):
                            continue
                        data[group][col] = data[group][col].str.slice(
                            stop=self.config.name_max_length
                        )

                # Save data
                data[group].to_parquet(path, engine="pyarrow", index=False)
                del data[group]
                if self.config.verbose > 0:
                    logger.info(f"Saved {group.value} data")

    def _execute(self) -> None:

        self._context = None

        self.parse(
            scenario="HISTORY",
            data_dir=self._get_save_path("DatafileCleaningComponent"),
            rel_datafile_path=self.config.history_rel_dir,
            output_dir=self._get_save_path() / "HISTORY",
        )

        iterator = tqdm(
            self.config.scenarios,
            total=len(self.config.scenarios),
            desc="Parsing .DATA file data for each scenario",
        )
        iterator.set_postfix({"scenario": None})
        for scenario in iterator:
            iterator.set_postfix({"scenario": scenario})

            self.parse(
                scenario=scenario,
                data_dir=self._get_save_path("DatafileCleaningComponent"),
                rel_datafile_path=self.config.scenarios_rel_dir[scenario],
                output_dir=self._get_save_path() / scenario,
            )
