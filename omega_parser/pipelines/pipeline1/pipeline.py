import warnings

warnings.filterwarnings("ignore")

import argparse
from pathlib import Path
from typing import *

from ...logger import get_logger
from ...utils.common import read_yaml
from .components import *

logger = get_logger("omega_parser.pipeline1")


def run_pipeline(config_file_path: Path) -> None:
    """
    Runs TNAV data parsing and preprocessing pipeline.

    Args:
        config_file_path (Path):
            Path to components config file.
    """
    logger.info(f"====================> STARTING TNAV PARSING & PREPROCESSING PIPELINE")

    config = read_yaml(path=config_file_path)

    for comp_class_name in config["components"]:
        component = globals()[comp_class_name](config=config)
        component.run()

    logger.info(f"<==================== FINISHED TNAV PARSING & PREPROCESSING PIPELINE")
