"""
Defines the following processing pipelines:
    run_preprocess_pipeline:
        Preprocess raw scenario data so that it is ready to be used
        by MultiModelManager.
    run_training_pipeline:
        Runs the training pipeline for a ReservoirModel.

By default run_training_pipeline pipeline is called when the script is called.

Args:
    --config-file (-cf):
        Path to components config file.
"""

import warnings

warnings.filterwarnings("ignore")

import argparse
from pathlib import Path
from typing import *

from .components import *
from .logger import logger
from .utils.common import read_yaml


def run_training_pipeline(
    config_file_path: Path,
) -> None:
    """
    Runs reservoir model's training pipeline for the given components config stored
    in config_file_path.

    Args:
        config_file_path (Path):
            Path to components config file.
    """
    logger.info(
        f"====================> STARTING TRAINING PIPELINE FOR RESERVOIR MODEL"
    )

    config = read_yaml(path=config_file_path)

    for comp_class_name in config["components"]:
        component = globals()[comp_class_name](config=config)
        component.run()

    logger.info(
        f"<==================== FINISHED TRAINING PIPELINE FOR RESERVOIR MODEL"
    )


def main():
    """
    Runs run_training_pipeline pipeline with the arguments provided via cli.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--config-file", type=str, default="")

    args = parser.parse_args()

    if args.config_file == "":
        msg = "value for --config-file was not specified"
        logger.error(msg)
        raise ValueError(msg)

    run_training_pipeline(
        config_file_path=Path(args.config_file),
    )


if __name__ == "__main__":
    main()
