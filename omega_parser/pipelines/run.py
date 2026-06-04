import warnings

warnings.filterwarnings("ignore")

import argparse
from pathlib import Path

from ..logger import get_logger

logger = get_logger("omega_parser.pipelines")


def main():
    """
    Runs a pipeline given its name and a path to the corresponding
    configuration file.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--config-file", type=str, default="")
    parser.add_argument("-p", "--pipeline", type=str, default="")

    args = parser.parse_args()

    if args.config_file == "":
        msg = "value for --config-file was not specified"
        logger.error(msg)
        raise ValueError(msg)

    if args.pipeline == "":
        msg = "value for --pipeline was not specified"
        logger.error(msg)
        raise ValueError(msg)

    if args.pipeline == "pipeline1":
        from .pipeline1.pipeline import run_pipeline
    else:
        msg = f"Uknown pipeline is specified: {args.pipeline }"
        logger.error(msg)
        raise ValueError(msg)

    run_pipeline(config_file_path=Path(args.config_file))


if __name__ == "__main__":
    main()
